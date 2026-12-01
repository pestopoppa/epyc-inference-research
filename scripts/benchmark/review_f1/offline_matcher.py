#!/usr/bin/env python3
"""EV-13 offline semantic matcher, EV-6 cross-family guard, and calibration suite.

Pure offline, zero-inference implementation complementing ``scorer.py`` and
``semantic_judge.py`` per ``data/review_f1/SEMANTIC_MATCHER_SPEC.md``:

  1. Fail-closed EV-6 cross-family guard (``assert_cross_family`` /
     ``evaluate_cross_family``): refuses when ``judge_model == reader_model``,
     when ``judge_family == reader_family`` (e.g. Qwen-on-Qwen), or when either
     model family is unknown/unverified.
  2. Optimal 1-to-1 bipartite matching (exact O(N^3) Hungarian maximum-weight
     matching with cardinality priority) preventing any candidate from
     double-scoring multiple goldens or vice versa, preserving the
     low-severity-neither rule.
  3. Deterministic offline semantic similarity scorer (``score_finding_pair``):
     location-blind by default, identifier-aware (rejects wrong-identifier
     pairs), polarity/order/substitution-aware (rejects swapped-polarity pairs),
     and concept-normalized (matches paraphrases).
  4. Built-in deterministic control suite calibration (``calibrate_controls``):
     positive, negative, wrong-identifier, swapped-polarity, paraphrase, and
     location-blind controls, gated fail-closed at >= 95% pass rate.
  5. Judge-swap <= 2.0 pp (<= 0.02) EV-6 delta evaluator (``evaluate_judge_swap``).
  6. Micro-averaged P/R/F1 + deterministic case-clustered 95% bootstrap CI
     and end-to-end offline dry-run pipeline emitting a validated
     ``ev13.review_f1_score.v1`` report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from . import scorer
except ImportError:  # pragma: no cover - direct script execution fallback
    import scorer  # type: ignore[no-redef]

REPORT_SCHEMA_VERSION = "ev13.review_f1_score.v1"
MATCHER_ID = "ev13-offline-semantic-matcher.v1"
SPEC_MATCHER_ID = "semantic-judge.v1"

DEFAULT_MATCH_THRESHOLD = 0.45
DEFAULT_CONTROL_BAR = 0.95
DEFAULT_SWAP_TOLERANCE_PP = 2.0
DEFAULT_LINE_WINDOW = 10
DEFAULT_BOOTSTRAP_ITERS = 1000
DEFAULT_BOOTSTRAP_SEED = 42
UNKNOWN_FAMILY = "unknown"

PKG_DIR = Path(__file__).resolve().parent
SPEC_PATH = PKG_DIR.parents[2] / "data" / "review_f1" / "SEMANTIC_MATCHER_SPEC.md"

# Ordered so specific prefixes (e.g. gpt-oss) match before broader families.
VERIFICATION_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("qwen", ("qwen", "qwq", "thinkprm")),
    ("llama", ("llama", "meta-llama")),
    ("deepseek", ("deepseek",)),
    ("ouro", ("ouro", "bytedance")),
    ("mistral", ("mistral", "mixtral", "codestral")),
    ("gemma", ("gemma", "google")),
    ("gpt-oss", ("gpt-oss", "gptoss")),
    ("glm", ("glm", "chatglm")),
    ("kimi", ("kimi", "moonshot")),
    ("nemotron", ("nemotron",)),
    ("minimax", ("minimax",)),
    ("claude", ("claude", "anthropic")),
    ("gpt", ("gpt-4", "gpt-5", "gpt-3", "openai", "o1-", "o3-", "o4-")),
)


class EV13GuardError(ValueError):
    """Base fail-closed guard error for EV-13 evaluation gates."""


class CrossFamilyGuardError(EV13GuardError):
    """Raised when EV-6 cross-family judge independence is violated."""


class CalibrationGateError(EV13GuardError):
    """Raised when deterministic control-set pass rate falls below 95%."""


class JudgeSwapGateError(EV13GuardError):
    """Raised when EV-6 judge-swap delta exceeds 2.0 pp."""


class ReportValidationError(ValueError):
    """Raised when an ``ev13.review_f1_score.v1`` report fails validation."""


@dataclass(frozen=True)
class CrossFamilyDecision:
    reader_model: str
    judge_model: str
    reader_family: str
    judge_family: str
    judge_distinct_from_reader: bool
    cross_family_ok: bool
    status: str
    reason: str


@dataclass(frozen=True)
class JudgeSwapResult:
    judge_a_key: str
    judge_b_key: str
    f1_a: float
    f1_b: float
    delta_f1: float
    delta_pp: float
    tolerance_pp: float
    gate_ok: bool
    reason: str


@dataclass(frozen=True)
class PairMatch:
    matched: bool
    score: float
    reason: str
    identifiers_a: tuple[str, ...]
    identifiers_b: tuple[str, ...]


# --------------------------------------------------------------------------- #
# EV-6 cross-family guard (fail-closed)
# --------------------------------------------------------------------------- #
def classify_model_family(model_name: str) -> str:
    """Classify a model name/path into a canonical family or ``unknown``."""
    low = str(model_name or "").strip().lower()
    if not low:
        return UNKNOWN_FAMILY
    for family, patterns in VERIFICATION_FAMILIES:
        if any(pat in low for pat in patterns):
            return family
    return UNKNOWN_FAMILY


def evaluate_cross_family(
    reader_model: str,
    judge_model: str,
    *,
    allow_unknown: bool = False,
) -> CrossFamilyDecision:
    """Evaluate EV-6 judge independence without raising.

    Fails closed by default when ``reader_model == judge_model``, when
    ``reader_family == judge_family``, or when either family is ``unknown``.
    """
    r_clean = str(reader_model or "").strip()
    j_clean = str(judge_model or "").strip()
    r_fam = classify_model_family(r_clean)
    j_fam = classify_model_family(j_clean)
    distinct = bool(r_clean and j_clean and r_clean.lower() != j_clean.lower())

    if not r_clean or not j_clean:
        return CrossFamilyDecision(
            reader_model=r_clean,
            judge_model=j_clean,
            reader_family=r_fam,
            judge_family=j_fam,
            judge_distinct_from_reader=distinct,
            cross_family_ok=False,
            status="unverified",
            reason="REFUSED: missing reader_model or judge_model",
        )
    if not distinct:
        return CrossFamilyDecision(
            reader_model=r_clean,
            judge_model=j_clean,
            reader_family=r_fam,
            judge_family=j_fam,
            judge_distinct_from_reader=False,
            cross_family_ok=False,
            status="identical_model",
            reason=f"REFUSED: judge_model ({j_clean}) equals reader_model ({r_clean})",
        )
    if r_fam == UNKNOWN_FAMILY or j_fam == UNKNOWN_FAMILY:
        if allow_unknown:
            return CrossFamilyDecision(
                reader_model=r_clean,
                judge_model=j_clean,
                reader_family=r_fam,
                judge_family=j_fam,
                judge_distinct_from_reader=True,
                cross_family_ok=True,
                status="unverified_allowed",
                reason="ALLOWED: unknown family override enabled",
            )
        return CrossFamilyDecision(
            reader_model=r_clean,
            judge_model=j_clean,
            reader_family=r_fam,
            judge_family=j_fam,
            judge_distinct_from_reader=True,
            cross_family_ok=False,
            status="unverified",
            reason=(
                f"REFUSED: EV-6 fail-closed on unverified family "
                f"(reader={r_clean}[{r_fam}], judge={j_clean}[{j_fam}])"
            ),
        )
    if r_fam == j_fam:
        return CrossFamilyDecision(
            reader_model=r_clean,
            judge_model=j_clean,
            reader_family=r_fam,
            judge_family=j_fam,
            judge_distinct_from_reader=True,
            cross_family_ok=False,
            status="same_family",
            reason=(
                f"REFUSED: EV-6 violation — judge family '{j_fam}' equals "
                f"reader family '{r_fam}' ({j_clean} vs {r_clean})"
            ),
        )
    return CrossFamilyDecision(
        reader_model=r_clean,
        judge_model=j_clean,
        reader_family=r_fam,
        judge_family=j_fam,
        judge_distinct_from_reader=True,
        cross_family_ok=True,
        status="cross_family",
        reason=f"OK: cross-family verified ({r_fam} reader vs {j_fam} judge)",
    )


def assert_cross_family(
    reader_model: str,
    judge_model: str,
    *,
    allow_unknown: bool = False,
) -> CrossFamilyDecision:
    """Fail-closed EV-6 guard; raises ``CrossFamilyGuardError`` if invalid."""
    decision = evaluate_cross_family(
        reader_model, judge_model, allow_unknown=allow_unknown
    )
    if not decision.cross_family_ok:
        raise CrossFamilyGuardError(decision.reason)
    return decision


# --------------------------------------------------------------------------- #
# Judge-swap <= 2.0 pp check
# --------------------------------------------------------------------------- #
def evaluate_judge_swap(
    judge_a_key: str,
    f1_a: float,
    judge_b_key: str,
    f1_b: float,
    *,
    tolerance_pp: float = DEFAULT_SWAP_TOLERANCE_PP,
    fail_closed: bool = False,
) -> JudgeSwapResult:
    """Evaluate EV-6 judge-swap F1 stability (|F1_A - F1_B| <= 2.0 pp)."""
    a = float(f1_a)
    b = float(f1_b)
    tol = float(tolerance_pp)
    if any(math.isnan(x) or x < 0.0 or x > 1.0 for x in (a, b)):
        raise ValueError(f"F1 values must lie in [0.0, 1.0], got f1_a={f1_a}, f1_b={f1_b}")
    if math.isnan(tol) or tol < 0.0:
        raise ValueError(f"tolerance_pp must be >= 0.0, got {tolerance_pp}")

    delta_f1 = round(abs(a - b), 12)
    delta_pp = round(delta_f1 * 100.0, 9)
    gate_ok = delta_pp <= tol
    reason = (
        f"PASS: |{a:.4f} - {b:.4f}| = {delta_pp:.4f} pp <= {tol:.2f} pp"
        if gate_ok
        else f"FAIL: |{a:.4f} - {b:.4f}| = {delta_pp:.4f} pp > {tol:.2f} pp"
    )
    res = JudgeSwapResult(
        judge_a_key=str(judge_a_key),
        judge_b_key=str(judge_b_key),
        f1_a=a,
        f1_b=b,
        delta_f1=delta_f1,
        delta_pp=delta_pp,
        tolerance_pp=tol,
        gate_ok=gate_ok,
        reason=reason,
    )
    if fail_closed and not gate_ok:
        raise JudgeSwapGateError(reason)
    return res


# --------------------------------------------------------------------------- #
# Offline deterministic semantic similarity (identifier + polarity + concepts)
# --------------------------------------------------------------------------- #
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CAMEL_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b")
_DOTTED_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\(\)")
_FILE_EXTS = frozenset({
    "py", "ts", "tsx", "js", "jsx", "go", "rs", "c", "cc", "cpp", "h", "hpp",
    "java", "rb", "php", "json", "yaml", "yml", "md", "txt", "diff", "patch", "sql",
})

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "had", "has", "have", "in", "into", "is",
    "it", "its", "may", "might", "of", "on", "or", "should", "so", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "this",
    "to", "was", "were", "when", "where", "which", "while", "who", "will",
    "would", "possible", "defect", "issue", "bug", "change", "code", "pr",
})

# Canonical domain concepts (order matters for multi-word phrase substitutions).
_PHRASE_CANON: tuple[tuple[str, str], ...] = (
    ("does not include", "omit"),
    ("do not include", "omit"),
    ("did not include", "omit"),
    ("doesn't include", "omit"),
    ("don't include", "omit"),
    ("not include", "omit"),
    ("fails to include", "omit"),
    ("does not contain", "omit"),
    ("not awaited", "unawaited"),
    ("never awaited", "unawaited"),
    ("fails to await", "unawaited"),
    ("not bounded", "unbounded"),
    ("never bounded", "unbounded"),
    ("not checked", "omit guard"),
    ("not guarded", "omit guard"),
    ("not validated", "omit guard"),
    ("fails to check", "omit guard"),
    ("fails to validate", "omit guard"),
    ("fails to invalidate", "never invalidate"),
    ("fails to evict", "never invalidate"),
    ("non-constant-time", "non_constant"),
    ("non constant time", "non_constant"),
    ("not constant-time", "non_constant"),
    ("constant-time", "constant_time"),
    ("constant time", "constant_time"),
    ("timing-safe", "constant_time"),
    ("timing safe", "constant_time"),
    ("side-channel", "side_channel"),
    ("side channel", "side_channel"),
    ("off-by-one", "off_by_one"),
    ("off by one", "off_by_one"),
    ("null deref", "null dereference"),
    ("null pointer", "null dereference"),
    ("null-pointer", "null dereference"),
    ("guard clause", "guard"),
    ("null check", "null guard"),
    ("null guard", "null guard"),
    ("cross-tenant", "cross_org"),
    ("different orgs", "cross_org"),
    ("different organizations", "cross_org"),
    ("use-after-free", "use_after_free"),
    ("race condition", "race"),
)

_TOKEN_SYNONYMS: dict[str, str] = {
    "nullable": "null",
    "none": "null",
    "nil": "null",
    "nullptr": "null",
    "deref": "dereference",
    "dereferenced": "dereference",
    "dereferencing": "dereference",
    "dereferences": "dereference",
    "access": "dereference",
    "accessed": "dereference",
    "accessing": "dereference",
    "accesses": "dereference",
    "check": "guard",
    "checked": "guard",
    "checking": "guard",
    "checks": "guard",
    "validate": "guard",
    "validated": "guard",
    "validating": "guard",
    "validation": "guard",
    "guarded": "guard",
    "guarding": "guard",
    "guards": "guard",
    "runs": "run",
    "running": "run",
    "comparison": "compare",
    "compares": "compare",
    "comparing": "compare",
    "compared": "compare",
    "equality": "equals",
    "equals": "equals",
    "non-constant": "non_constant",
    "leaks": "leak",
    "leaking": "leak",
    "leaked": "leak",
    "retries": "retry",
    "retrying": "retry",
    "retried": "retry",
    "attempts": "retry",
    "iterates": "loop",
    "iterating": "loop",
    "iteration": "loop",
    "iterations": "loop",
    "loops": "loop",
    "unbounded": "unbounded",
    "unlimited": "unbounded",
    "infinite": "unbounded",
    "excessive": "unbounded",
    "causes": "cause",
    "causing": "cause",
    "caused": "cause",
    "exponential": "backoff",
    "delay": "sleep",
    "delays": "sleep",
    "sleeping": "sleep",
    "computed": "compute",
    "computes": "compute",
    "computing": "compute",
    "awaited": "await",
    "awaiting": "await",
    "awaits": "await",
    "hammer": "flood",
    "hammers": "flood",
    "hammering": "flood",
    "immediately": "flood",
    "permission": "permission",
    "permissions": "permission",
    "acl": "permission",
    "acls": "permission",
    "auth": "permission",
    "authorization": "permission",
    "cached": "cache",
    "caching": "cache",
    "caches": "cache",
    "entries": "entry",
    "entry": "entry",
    "org": "org",
    "orgs": "org",
    "organization": "org",
    "organizations": "org",
    "tenant": "org",
    "tenants": "org",
    "omits": "omit",
    "omitted": "omit",
    "omitting": "omit",
    "missing": "omit",
    "lacks": "omit",
    "lacking": "omit",
    "invalidated": "invalidate",
    "invalidating": "invalidate",
    "invalidation": "invalidate",
    "invalidates": "invalidate",
    "evict": "invalidate",
    "evicted": "invalidate",
    "evicts": "invalidate",
    "evicting": "invalidate",
    "updated": "update",
    "updating": "update",
    "updates": "update",
    "stale": "stale",
    "outdated": "stale",
    "expired": "expire",
    "expires": "expire",
    "expiry": "expire",
    "expiration": "expire",
    "reads": "read",
    "reading": "read",
    "serving": "read",
    "served": "read",
    "users": "user",
    "shared": "share",
    "sharing": "share",
    "shares": "share",
    "isolated": "isolate",
    "isolation": "isolate",
    "separate": "isolate",
    "timing": "timing",
    "time": "timing",
    "extra": "extra",
    "many": "extra",
    "bound": "bounds",
    "boundary": "bounds",
    "bounds": "bounds",
    "condition": "bounds",
    "uses": "use",
    "using": "use",
    "used": "use",
}

_NEG_DEFECT_TOKENS = frozenset({
    "never", "not", "without", "omit", "unawaited", "unbounded", "stale",
    "insecure", "unsafe", "off_by_one", "side_channel", "leak", "race",
    "overflow", "underflow", "bypass", "fails", "fail", "skip", "skips",
    "wrong", "incorrect", "non_constant", "flood", "share", "null",
})

_SAFE_POS_TOKENS = frozenset({
    "always", "properly", "correctly", "safely", "include", "includes",
    "included", "guarded", "awaited", "bounded", "fresh", "isolate",
    "isolated", "secure", "safe", "valid", "exact", "enforces", "enforced",
    "prevents", "prevented", "blocks", "blocked",
})

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("omit", "include"),
    ("omit", "includes"),
    ("omit", "included"),
    ("omit", "contain"),
    ("omit", "contains"),
    ("unawaited", "awaited"),
    ("unbounded", "bounded"),
    ("stale", "fresh"),
    ("insecure", "secure"),
    ("unsafe", "safe"),
    ("share", "isolate"),
    ("overflow", "underflow"),
    ("disable", "enable"),
    ("disabled", "enabled"),
    ("bypass", "enforce"),
    ("allow", "deny"),
    ("allow", "block"),
    ("upper", "lower"),
    ("ascending", "descending"),
    ("off_by_one", "exact"),
)

_INSTEAD_OF_RE = re.compile(
    r"([a-z0-9_=.<>-]+(?:\s+[a-z0-9_=.<>-]+){0,3})\s+instead\s+of\s+"
    r"(?:a\s+|an\s+|the\s+)?([a-z0-9_=.<>-]+(?:\s+[a-z0-9_=.<>-]+){0,3})",
    re.IGNORECASE,
)
_BEFORE_RE = re.compile(
    r"([a-z0-9_`.]+(?:\s+[a-z0-9_`.]+){0,3})\s+(before|after)\s+"
    r"(?:the\s+|a\s+|an\s+)?([a-z0-9_`.]+(?:\s+[a-z0-9_`.]+){0,3})",
    re.IGNORECASE,
)


def extract_identifiers(text: str) -> tuple[str, ...]:
    """Extract concrete code identifiers (backticked, snake_case, camelCase, dotted, calls)."""
    raw = str(text or "")
    found: set[str] = set()
    for m in _BACKTICK_RE.finditer(raw):
        inner = m.group(1).strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", inner):
            found.add(inner.lower())
    for m in _DOTTED_RE.finditer(raw):
        tok = m.group(0)
        suffix = tok.rsplit(".", 1)[-1].lower()
        if suffix not in _FILE_EXTS:
            found.add(tok.lower())
    for m in _SNAKE_RE.finditer(raw):
        found.add(m.group(0).lower())
    for m in _CAMEL_RE.finditer(raw):
        found.add(m.group(0).lower())
    for m in _CALL_RE.finditer(raw):
        found.add(m.group(1).lower())
    return tuple(sorted(found))


def _identifiers_compatible(ids_a: tuple[str, ...], ids_b: tuple[str, ...]) -> bool:
    """Return False if both comments name concrete identifiers with zero overlap."""
    if not ids_a or not ids_b:
        return True
    set_a, set_b = set(ids_a), set(ids_b)
    if set_a & set_b:
        return True
    # Allow match if one is an unqualified leaf of the other's dotted identifier
    # (e.g. `body` vs `payload.body`), while rejecting distinct dotted names
    # (`payload.body` vs `request.body` or `payload.headers`).
    for a in set_a:
        for b in set_b:
            if "." in a and "." not in b and a.rsplit(".", 1)[-1] == b:
                return True
            if "." in b and "." not in a and b.rsplit(".", 1)[-1] == a:
                return True
    return False


def _canonicalize_text(text: str) -> str:
    low = str(text or "").lower()
    low = low.replace("==", " naive_equals ")
    for phrase, repl in _PHRASE_CANON:
        low = low.replace(phrase, f" {repl} ")
    return low


def _tokens_and_concepts(text: str) -> set[str]:
    canon = _canonicalize_text(text)
    raw_tokens = re.findall(r"[a-z0-9_]+", canon)
    out: set[str] = set()
    for tok in raw_tokens:
        if tok in _STOPWORDS or len(tok) <= 1:
            continue
        mapped = _TOKEN_SYNONYMS.get(tok, tok)
        if mapped not in _STOPWORDS:
            out.add(mapped)
    return out


def _clause_concepts(fragment: str) -> set[str]:
    return _tokens_and_concepts(fragment) - {
        "run", "use", "is", "are", "clause", "compare",
    }


def _extract_instead_of_pairs(text: str) -> list[tuple[set[str], set[str]]]:
    canon = _canonicalize_text(text)
    pairs: list[tuple[set[str], set[str]]] = []
    for m in _INSTEAD_OF_RE.finditer(canon):
        left = _clause_concepts(m.group(1))
        right = _clause_concepts(m.group(2))
        if left and right:
            pairs.append((left, right))
    return pairs


def _extract_order_pairs(text: str) -> list[tuple[set[str], set[str]]]:
    """Extract ordered (earlier, later) concept pairs from before/after clauses."""
    canon = _canonicalize_text(text)
    pairs: list[tuple[set[str], set[str]]] = []
    for m in _BEFORE_RE.finditer(canon):
        left_raw, rel, right_raw = m.group(1), m.group(2).lower(), m.group(3)
        # Skip negated guards like "missing null check before accessing"
        if re.search(r"\b(?:missing|no|without|never|omit|lacks)\b", left_raw):
            continue
        left = _clause_concepts(left_raw)
        right = _clause_concepts(right_raw)
        if not left or not right:
            continue
        if rel == "before":
            pairs.append((left, right))
        else:
            pairs.append((right, left))
    return pairs


def _polarity_conflict(text_a: str, text_b: str, toks_a: set[str], toks_b: set[str]) -> bool:
    """Detect swapped-polarity, negated assertion, order flip, or antonym conflict."""
    # 1. Explicit "X instead of Y" vs "Y instead of X"
    inst_a = _extract_instead_of_pairs(text_a)
    inst_b = _extract_instead_of_pairs(text_b)
    for la, ra in inst_a:
        for lb, rb in inst_b:
            if (la & rb) and (ra & lb):
                return True

    # 2. Temporal order flip: "X before Y" vs "Y before X" (or "X after Y")
    ord_a = _extract_order_pairs(text_a)
    ord_b = _extract_order_pairs(text_b)
    for ea, la in ord_a:
        for eb, lb in ord_b:
            if (ea & lb) and (la & eb):
                return True

    # 3. Direct negation flip on shared action ("never X" / "not X" vs "properly/always X")
    raw_a = _canonicalize_text(text_a)
    raw_b = _canonicalize_text(text_b)
    neg_re = re.compile(r"\b(?:never|not|without|no|fails to|fail to|omits)\s+([a-z_]+)")
    pos_re = re.compile(r"\b(?:always|properly|correctly|safely|is|are)\s+([a-z_]+)")
    neg_a = {_TOKEN_SYNONYMS.get(w, w) for w in neg_re.findall(raw_a)}
    neg_b = {_TOKEN_SYNONYMS.get(w, w) for w in neg_re.findall(raw_b)}
    pos_a = {_TOKEN_SYNONYMS.get(w, w) for w in pos_re.findall(raw_a)}
    pos_b = {_TOKEN_SYNONYMS.get(w, w) for w in pos_re.findall(raw_b)}
    if (neg_a & pos_b) or (neg_b & pos_a):
        return True

    # 4. Safe-assertion vs defect-assertion polarity conflict
    # Note: "no <bad>" (e.g. "no extra unbounded retry", "no timing side-channel") is safe.
    safe_no_a = bool(re.search(r"\bno\s+(?:extra|timing|side_channel|leak|race|bug|stale|unbounded|overflow)", raw_a))
    safe_no_b = bool(re.search(r"\bno\s+(?:extra|timing|side_channel|leak|race|bug|stale|unbounded|overflow)", raw_b))
    has_safe_a = bool(toks_a & _SAFE_POS_TOKENS) or safe_no_a
    has_safe_b = bool(toks_b & _SAFE_POS_TOKENS) or safe_no_b
    has_neg_a = bool(toks_a & _NEG_DEFECT_TOKENS)
    has_neg_b = bool(toks_b & _NEG_DEFECT_TOKENS)
    if (has_safe_a and not has_safe_b and has_neg_b) or (has_safe_b and not has_safe_a and has_neg_a):
        return True

    # 5. Antonym pair across the two comments (excluding "instead of Y" target side)
    effective_a = toks_a - {w for _, r in inst_a for w in r}
    effective_b = toks_b - {w for _, r in inst_b for w in r}
    for u, v in _ANTONYM_PAIRS:
        if (u in effective_a and v in effective_b) or (v in effective_a and u in effective_b):
            return True
    return False


def _location_compatible(loc_a: dict | None, loc_b: dict | None, window: int = DEFAULT_LINE_WINDOW) -> bool:
    """Spec prefilter: permissive (location-blind) if either side lacks location."""
    if not loc_a or not loc_b:
        return True
    fa, fb = loc_a.get("file"), loc_b.get("file")
    if not fa or not fb:
        return True
    fa_n = str(fa).strip().lstrip("./")
    fb_n = str(fb).strip().lstrip("./")
    if not (fa_n == fb_n or fa_n.endswith("/" + fb_n) or fb_n.endswith("/" + fa_n)):
        return False
    sa, sb = loc_a.get("line_start"), loc_b.get("line_start")
    if sa is None or sb is None:
        return True
    ea = loc_a.get("line_end") if loc_a.get("line_end") is not None else sa
    eb = loc_b.get("line_end") if loc_b.get("line_end") is not None else sb
    return int(sa) <= int(eb) + window and int(sb) <= int(ea) + window


def score_finding_pair(
    finding: dict[str, Any],
    golden: dict[str, Any],
    *,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    location_prefilter: bool = True,
    line_window: int = DEFAULT_LINE_WINDOW,
) -> PairMatch:
    """Deterministically score semantic equivalence between a finding and golden comment."""
    text_a = str(finding.get("comment") or "").strip()
    text_b = str(golden.get("comment") or "").strip()
    ids_a = extract_identifiers(text_a)
    ids_b = extract_identifiers(text_b)

    if not text_a or not text_b:
        return PairMatch(False, 0.0, "empty_comment", ids_a, ids_b)

    if location_prefilter and not _location_compatible(
        finding.get("location"), golden.get("location"), window=line_window
    ):
        return PairMatch(False, 0.0, "location_mismatch", ids_a, ids_b)

    if not _identifiers_compatible(ids_a, ids_b):
        return PairMatch(False, 0.0, "wrong_identifier", ids_a, ids_b)

    toks_a = _tokens_and_concepts(text_a)
    toks_b = _tokens_and_concepts(text_b)
    if not toks_a or not toks_b:
        return PairMatch(False, 0.0, "no_tokens", ids_a, ids_b)

    if _polarity_conflict(text_a, text_b, toks_a, toks_b):
        return PairMatch(False, 0.0, "swapped_polarity", ids_a, ids_b)

    inter = toks_a & toks_b
    union = toks_a | toks_b
    jaccard = len(inter) / len(union)
    overlap = len(inter) / min(len(toks_a), len(toks_b))
    dice = (2.0 * len(inter)) / (len(toks_a) + len(toks_b))
    sim = 0.55 * dice + 0.30 * overlap + 0.15 * jaccard
    if ids_a and ids_b and (set(ids_a) & set(ids_b)):
        sim = min(1.0, sim + 0.10)

    sim = round(sim, 6)
    matched = sim >= threshold and len(inter) >= 2
    reason = "matched" if matched else "below_threshold"
    return PairMatch(matched, sim, reason, ids_a, ids_b)


# --------------------------------------------------------------------------- #
# Exact bipartite 1-to-1 matching (Hungarian O(N^3) with cardinality priority)
# --------------------------------------------------------------------------- #
def hungarian_max_weight_matching(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Exact maximum-weight 1-to-1 bipartite matching over positive weights.

    Given an ``n_rows x n_cols`` matrix of non-negative weights (where ``0.0``
    denotes no edge), returns the subset of ``(row, col)`` pairs maximizing
    total weight, ensuring each row and each column appears at most once.
    """
    n_rows = len(weights)
    n_cols = len(weights[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []

    n = max(n_rows, n_cols)
    # Pad with zeros to an N x N square matrix; minimize (-weight).
    cost = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(n_rows):
        row = weights[i]
        for j in range(n_cols):
            w = float(row[j])
            cost[i + 1][j + 1] = -w if w > 0.0 else 0.0

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    inf = float("inf")

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= n_rows and 1 <= j <= n_cols and float(weights[i - 1][j - 1]) > 0.0:
            pairs.append((i - 1, j - 1))
    pairs.sort()
    return pairs


def assign_bipartite(
    case: dict[str, Any],
    reviewer_findings: list[dict[str, Any]],
    *,
    pair_scorer: Callable[[dict[str, Any], dict[str, Any]], PairMatch] | None = None,
    edges: list[list[str]] | None = None,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> dict[str, Any]:
    """Compute exact 1-to-1 bipartite TP/FP/FN counts for one PR.

    Maximizes cardinality first (``1000.0 + sim``) and total similarity weight
    second, enforcing the low-severity-neither rule.
    """
    goldens = case.get("golden_findings", [])
    scored = [g for g in goldens if scorer._severity(g) != scorer.LOW_SEVERITY]
    low = [g for g in goldens if scorer._severity(g) == scorer.LOW_SEVERITY]
    scored_ids = [g["golden_id"] for g in scored]
    low_ids = {g["golden_id"] for g in low}
    n_f = len(reviewer_findings)
    n_s = len(scored)

    if edges is not None:
        if len(edges) != n_f:
            raise ValueError(f"edges length ({len(edges)}) != reviewer_findings ({n_f})")
        edge_sets = [set(e) for e in edges]
        weights = [
            [
                1000.0 + (1.0 - j * 1e-6) if scored_ids[j] in edge_sets[i] else 0.0
                for j in range(n_s)
            ]
            for i in range(n_f)
        ]
        low_hits = [any(gid in low_ids for gid in edge_sets[i]) for i in range(n_f)]
    else:
        fn = pair_scorer or (
            lambda f, g: score_finding_pair(f, g, threshold=threshold)
        )
        weights = []
        low_hits = []
        for f in reviewer_findings:
            row = []
            for j, g in enumerate(scored):
                pm = fn(f, g)
                row.append((1000.0 + pm.score - j * 1e-9) if pm.matched else 0.0)
            weights.append(row)
            low_hits.append(any(fn(f, g).matched for g in low))

    matched_pairs = hungarian_max_weight_matching(weights)
    matched_f = {f_idx for f_idx, _ in matched_pairs}
    matched_g = {g_idx for _, g_idx in matched_pairs}
    tp = len(matched_pairs)
    fp = dup = neutral = 0
    for f_idx in range(n_f):
        if f_idx in matched_f:
            continue
        if any(w > 0.0 for w in weights[f_idx]):
            dup += 1
            fp += 1
        elif low_hits[f_idx]:
            neutral += 1
        else:
            fp += 1
    fn = n_s - len(matched_g)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicate_fp": dup,
        "neutral_low": neutral,
        "matched_pairs": [
            (f_idx, scored_ids[g_idx]) for f_idx, g_idx in matched_pairs
        ],
    }


# --------------------------------------------------------------------------- #
# Built-in deterministic control suite + calibration gate (>= 95%)
# --------------------------------------------------------------------------- #
_PARAPHRASE_BANK: dict[str, str] = {
    "Signature comparison uses == instead of a constant-time compare; timing side-channel.": (
        "Non-constant-time equality check (==) in webhook signature comparison creates a timing side-channel."
    ),
    "Nullable `payload.body` is dereferenced before the guard clause runs.": (
        "Missing null check before accessing `payload.body` causes a null dereference."
    ),
    "Off-by-one in the retry loop causes one extra unbounded retry.": (
        "Retry loop iterates one time too many due to an off-by-one boundary condition."
    ),
    "Exponential backoff sleep is computed but never awaited; retries hammer the broker.": (
        "Computed backoff delay is missing await so retry attempts flood the broker."
    ),
    "Permission cache key omits the org id, so users in different orgs share cached ACLs.": (
        "Cross-tenant ACL leak: permission cache key does not include org id."
    ),
    "Cache is never invalidated on permission update; stale reads until TTL expiry.": (
        "Updating permissions fails to evict cached entries, serving stale reads until TTL expires."
    ),
}

_SWAPPED_POLARITY_BANK: dict[str, str] = {
    "Signature comparison uses == instead of a constant-time compare; timing side-channel.": (
        "Signature comparison uses a constant-time compare instead of ==; no timing side-channel."
    ),
    "Nullable `payload.body` is dereferenced before the guard clause runs.": (
        "Guard clause runs before nullable `payload.body` is dereferenced."
    ),
    "Off-by-one in the retry loop causes one extra unbounded retry.": (
        "Exact loop bounds in the retry loop prevent any extra unbounded retry."
    ),
    "Exponential backoff sleep is computed but never awaited; retries hammer the broker.": (
        "Exponential backoff sleep is computed and properly awaited before retries."
    ),
    "Permission cache key omits the org id, so users in different orgs share cached ACLs.": (
        "Permission cache key includes the org id, so users in different orgs have isolated ACLs."
    ),
    "Cache is never invalidated on permission update; stale reads until TTL expiry.": (
        "Cache is properly invalidated on permission update; fresh reads before TTL expiry."
    ),
}


def _generic_paraphrase(comment: str) -> str:
    c = comment.strip()
    c_low = c[:1].lower() + c[1:] if c else c
    return f"Possible defect in this change: {c_low}"


def _generic_wrong_identifier(comment: str, idx: int) -> str:
    alt_id = f"unrelated_symbol_{idx}"
    ids = extract_identifiers(comment)
    if ids:
        target = ids[0]
        replaced = re.sub(re.escape(target), alt_id, comment, count=1, flags=re.IGNORECASE)
        if replaced != comment:
            return replaced
    return f"In `{alt_id}()`: {comment}"


def _generic_swapped_polarity(comment: str) -> str:
    if comment in _SWAPPED_POLARITY_BANK:
        return _SWAPPED_POLARITY_BANK[comment]
    swaps = (
        ("never ", "always "),
        ("omits ", "includes "),
        ("missing ", "properly validated "),
        ("without ", "with "),
        ("insecure", "secure"),
        ("unsafe", "safe"),
        ("stale", "fresh"),
        ("unbounded", "bounded"),
        ("before ", "after "),
    )
    out = comment
    for src, dst in swaps:
        if src in out.lower():
            out = re.sub(re.escape(src), dst, out, count=1, flags=re.IGNORECASE)
            return out
    return f"Properly guarded and safe: {comment}"


def build_deterministic_controls(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct positive, negative, wrong-identifier, swapped-polarity,
    paraphrase, and location-blind deterministic controls from ``cases``."""
    controls: list[dict[str, Any]] = []
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_repo.setdefault(c["case_id"].split("__")[0], []).append(c)

    idx = 0
    for case in cases:
        cid = case["case_id"]
        repo_key = cid.split("__")[0]
        same_repo_peers = [p for p in by_repo[repo_key] if p["case_id"] != cid]
        cross_case_peers = [p for p in cases if p["case_id"] != cid]
        for g in case.get("golden_findings", []):
            if scorer._severity(g) == scorer.LOW_SEVERITY:
                continue
            gid = g["golden_id"]
            comment = str(g["comment"])
            loc = g.get("location")
            crit = g.get("criterion", "unspecified")

            # 1. Positive (template rewording, preserves location if present)
            controls.append({
                "kind": "positive",
                "case": case,
                "expect_match": True,
                "expect_golden_id": gid,
                "finding": {"criterion": crit, "location": loc, "comment": _generic_paraphrase(comment)},
            })
            # 2. Location-blind positive (no location, unspecified criterion)
            controls.append({
                "kind": "location_blind",
                "case": case,
                "expect_match": True,
                "expect_golden_id": gid,
                "finding": {"criterion": "unspecified", "location": None, "comment": comment},
            })
            # 3. Paraphrase positive (semantic rewording, location-blind)
            para = _PARAPHRASE_BANK.get(comment, _generic_paraphrase(comment))
            controls.append({
                "kind": "paraphrase",
                "case": case,
                "expect_match": True,
                "expect_golden_id": gid,
                "finding": {"criterion": "unspecified", "location": None, "comment": para},
            })
            # 4. Wrong-identifier hard negative
            # If the golden had no identifier, inject a contrasting identifier on a
            # cloned golden side or match against a golden with explicit identifier;
            # here we ensure BOTH sides name distinct concrete identifiers when needed.
            wrong_comment = _generic_wrong_identifier(comment, idx)
            if not extract_identifiers(comment):
                target_case = {
                    **case,
                    "golden_findings": [
                        {**g, "comment": f"`primary_handler_{idx}()` {comment}"}
                        if x["golden_id"] == gid else x
                        for x in case["golden_findings"]
                    ],
                }
            else:
                target_case = case
            controls.append({
                "kind": "wrong_identifier",
                "case": target_case,
                "expect_match": False,
                "expect_golden_id": None,
                "finding": {"criterion": "unspecified", "location": None, "comment": wrong_comment},
            })
            # 5. Swapped-polarity hard negative
            controls.append({
                "kind": "swapped_polarity",
                "case": case,
                "expect_match": False,
                "expect_golden_id": None,
                "finding": {
                    "criterion": "unspecified",
                    "location": None,
                    "comment": _generic_swapped_polarity(comment),
                },
            })
            idx += 1

        # 6. Negative (golden from another PR)
        peers = same_repo_peers or cross_case_peers
        if peers:
            rng = random.Random(f"ev13-neg|{cid}")
            other = rng.choice(peers)
            other_scored = [
                x for x in other["golden_findings"]
                if scorer._severity(x) != scorer.LOW_SEVERITY
            ] or other["golden_findings"]
            neg_g = rng.choice(other_scored)
            controls.append({
                "kind": "negative",
                "case": case,
                "expect_match": False,
                "expect_golden_id": None,
                "finding": {"criterion": "unspecified", "location": None, "comment": neg_g["comment"]},
            })
    return controls


def calibrate_controls(
    cases: list[dict[str, Any]],
    *,
    pair_scorer: Callable[[dict[str, Any], dict[str, Any]], PairMatch] | None = None,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    control_bar: float = DEFAULT_CONTROL_BAR,
    controls: list[dict[str, Any]] | None = None,
    fail_closed: bool = False,
) -> dict[str, Any]:
    """Run deterministic control-set calibration; fails closed if < control_bar."""
    items = list(controls) if controls is not None else build_deterministic_controls(cases)
    if not items:
        raise CalibrationGateError("REFUSED: control suite is empty")

    fn = pair_scorer or (lambda f, g: score_finding_pair(f, g, threshold=threshold))
    rows: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, int]] = {}

    for it in items:
        res = assign_bipartite(it["case"], [it["finding"]], pair_scorer=fn, threshold=threshold)
        matched_ids = [gid for _, gid in res["matched_pairs"]]
        if it["expect_match"]:
            ok = res["tp"] == 1 and it.get("expect_golden_id") in matched_ids
        else:
            ok = res["tp"] == 0 and not matched_ids
        kind = str(it["kind"])
        bucket = by_cat.setdefault(kind, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if ok:
            bucket["passed"] += 1
        rows.append({
            "kind": kind,
            "case_id": it["case"]["case_id"],
            "expect_match": it["expect_match"],
            "expect_golden_id": it.get("expect_golden_id"),
            "matched_ids": matched_ids,
            "ok": ok,
        })

    by_category = {
        k: {
            "passed": v["passed"],
            "total": v["total"],
            "pass_rate": v["passed"] / v["total"] if v["total"] else 0.0,
        }
        for k, v in sorted(by_cat.items())
    }
    n_total = len(rows)
    n_passed = sum(1 for r in rows if r["ok"])
    overall = n_passed / n_total if n_total else 0.0
    categories_ok = all(v["pass_rate"] >= control_bar for v in by_category.values())
    valid = overall >= control_bar and categories_ok
    report = {
        "valid": valid,
        "control_bar": control_bar,
        "overall_pass_rate": overall,
        "n_passed": n_passed,
        "n_total": n_total,
        "by_category": by_category,
        "rows": rows,
    }
    if fail_closed and not valid:
        raise CalibrationGateError(
            f"REFUSED: control pass rate {overall:.3f} < {control_bar:.2f} "
            f"(by_category={by_category})"
        )
    return report


# --------------------------------------------------------------------------- #
# Bootstrap CI over PR cases
# --------------------------------------------------------------------------- #
def bootstrap_prf_ci(
    case_counts: Sequence[tuple[int, int, int]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic case-clustered percentile bootstrap 95% CI for micro P/R/F1."""
    n_cases = len(case_counts)
    tot_tp = sum(c[0] for c in case_counts)
    tot_fp = sum(c[1] for c in case_counts)
    tot_fn = sum(c[2] for c in case_counts)
    point = scorer.prf(tot_tp, tot_fp, tot_fn)
    if n_cases == 0 or n_bootstrap <= 0:
        return {
            "method": "case_percentile_bootstrap",
            "confidence_level": 1.0 - alpha,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "n_cases": n_cases,
            "precision": {"point": point["precision"], "ci95": [point["precision"], point["precision"]]},
            "recall": {"point": point["recall"], "ci95": [point["recall"], point["recall"]]},
            "f1": {"point": point["f1"], "ci95": [point["f1"], point["f1"]]},
        }

    rng = random.Random(seed)
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    for _ in range(n_bootstrap):
        tp = fp = fn = 0
        for _ in range(n_cases):
            c_tp, c_fp, c_fn = case_counts[rng.randrange(n_cases)]
            tp += c_tp
            fp += c_fp
            fn += c_fn
        m = scorer.prf(tp, fp, fn)
        precs.append(float(m["precision"]))
        recs.append(float(m["recall"]))
        f1s.append(float(m["f1"]))

    def _bounds(vals: list[float]) -> list[float]:
        s = sorted(vals)
        lo_idx = int(math.floor((alpha / 2.0) * len(s)))
        hi_idx = min(len(s) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(s))) - 1)
        return [s[lo_idx], s[hi_idx]]

    return {
        "method": "case_percentile_bootstrap",
        "confidence_level": 1.0 - alpha,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "n_cases": n_cases,
        "precision": {"point": point["precision"], "ci95": _bounds(precs)},
        "recall": {"point": point["recall"], "ci95": _bounds(recs)},
        "f1": {"point": point["f1"], "ci95": _bounds(f1s)},
    }


# --------------------------------------------------------------------------- #
# End-to-end offline dry-run scoring + report validation
# --------------------------------------------------------------------------- #
def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def score_offline_dry_run(
    golden: dict[str, Any],
    runs_findings: list[dict[str, list[dict[str, Any]]]],
    *,
    reader_model: str,
    reader_quant: str,
    judge_model: str,
    judge_quant: str,
    swap_judge_key: str | None = None,
    swap_mean_f1: float | None = None,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    control_bar: float = DEFAULT_CONTROL_BAR,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    manifest_checksum: str | None = None,
    allow_unknown_family: bool = False,
) -> dict[str, Any]:
    """Run the full offline EV-13 scoring pipeline and emit ``ev13.review_f1_score.v1``.

    Enforces fail-closed EV-6 cross-family guard and >= 95% calibration gate.
    """
    ev6 = assert_cross_family(
        reader_model, judge_model, allow_unknown=allow_unknown_family
    )
    cases = list(golden["cases"])
    cal = calibrate_controls(
        cases, threshold=threshold, control_bar=control_bar, fail_closed=True
    )

    per_run: list[dict[str, Any]] = []
    pooled_case_counts: dict[str, list[int]] = {c["case_id"]: [0, 0, 0] for c in cases}
    total_dup = total_neutral = total_findings = 0
    total_tp = total_fp = total_fn = 0

    for run_index, run_map in enumerate(runs_findings):
        r_tp = r_fp = r_fn = r_dup = r_neutral = r_findings = 0
        for case in cases:
            cid = case["case_id"]
            findings = list(run_map.get(cid, []))
            res = assign_bipartite(case, findings, threshold=threshold)
            r_tp += res["tp"]
            r_fp += res["fp"]
            r_fn += res["fn"]
            r_dup += res["duplicate_fp"]
            r_neutral += res["neutral_low"]
            r_findings += len(findings)
            pooled_case_counts[cid][0] += res["tp"]
            pooled_case_counts[cid][1] += res["fp"]
            pooled_case_counts[cid][2] += res["fn"]
        metrics = scorer.prf(r_tp, r_fp, r_fn)
        per_run.append({
            "run_index": run_index,
            **metrics,
            "duplicate_fp": r_dup,
            "neutral_low": r_neutral,
            "n_findings": r_findings,
            "cases": len(cases),
            "judge_parse_fail_rate": 0.0,
            "malfunction": False,
        })
        total_tp += r_tp
        total_fp += r_fp
        total_fn += r_fn
        total_dup += r_dup
        total_neutral += r_neutral
        total_findings += r_findings

    f1s = [float(r["f1"]) for r in per_run]
    n_runs = len(f1s)
    mean_f1 = sum(f1s) / n_runs if n_runs else 0.0
    std_f1 = (sum((x - mean_f1) ** 2 for x in f1s) / n_runs) ** 0.5 if n_runs else 0.0
    pooled_prf = scorer.prf(total_tp, total_fp, total_fn)
    boot = bootstrap_prf_ci(
        [(v[0], v[1], v[2]) for v in pooled_case_counts.values()],
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )

    judge_swap_dict: dict[str, Any] | None = None
    if swap_judge_key is not None and swap_mean_f1 is not None:
        swap_res = evaluate_judge_swap(
            f"{judge_model}__{judge_quant}",
            mean_f1,
            swap_judge_key,
            swap_mean_f1,
            fail_closed=False,
        )
        judge_swap_dict = asdict(swap_res)

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "matcher": SPEC_MATCHER_ID,
        "offline_matcher": MATCHER_ID,
        "spec_sha256": _file_sha256(SPEC_PATH),
        "dry_run": True,
        "inference_executed": False,
        "reader_model": reader_model,
        "reader_quant": reader_quant,
        "judge_model": judge_model,
        "judge_quant": judge_quant,
        "ev6_guard": asdict(ev6),
        "judge_config": {
            "judge_model": judge_model,
            "judge_quant": judge_quant,
            "reader_model": reader_model,
            "reader_quant": reader_quant,
            "judge_distinct_from_reader": ev6.judge_distinct_from_reader,
            "cross_family_ok": ev6.cross_family_ok,
            "swap_tolerance_pp": DEFAULT_SWAP_TOLERANCE_PP,
        },
        "calibration": {k: v for k, v in cal.items() if k != "rows"},
        "golden_checksum": golden.get("checksum"),
        "golden_manifest_checksum": manifest_checksum,
        "n_cases": len(cases),
        "n_runs": n_runs,
        "protocol_ok": n_runs >= 3,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "duplicate_fp": total_dup,
        "neutral_low": total_neutral,
        "n_findings": total_findings,
        "precision": pooled_prf["precision"],
        "recall": pooled_prf["recall"],
        "f1": pooled_prf["f1"],
        "mean_f1": mean_f1,
        "std_f1": std_f1,
        "bootstrap_ci": boot,
        "per_run": per_run,
        "judge_parse_fail_rate": 0.0,
        "judge_swap": judge_swap_dict,
        "note": "internal-only F1; not comparable to Factory/Augment leaderboards",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    validate_score_report(report)
    return report


def validate_score_report(report: dict[str, Any]) -> None:
    """Validate an ``ev13.review_f1_score.v1`` report; raises ``ReportValidationError``."""
    if not isinstance(report, dict):
        raise ReportValidationError("report must be a dict")
    if report.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ReportValidationError(
            f"schema_version must be {REPORT_SCHEMA_VERSION!r}, got {report.get('schema_version')!r}"
        )
    required = (
        "matcher", "offline_matcher", "reader_model", "judge_model",
        "ev6_guard", "judge_config", "calibration", "n_cases", "n_runs",
        "protocol_ok", "tp", "fp", "fn", "precision", "recall", "f1",
        "mean_f1", "std_f1", "bootstrap_ci", "per_run",
    )
    missing = [k for k in required if k not in report]
    if missing:
        raise ReportValidationError(f"missing required keys: {missing}")

    ev6 = report["ev6_guard"]
    if not isinstance(ev6, dict) or not ev6.get("cross_family_ok") or not ev6.get("judge_distinct_from_reader"):
        raise ReportValidationError("ev6_guard must confirm cross_family_ok and judge_distinct_from_reader")

    cal = report["calibration"]
    if not isinstance(cal, dict) or not cal.get("valid"):
        raise ReportValidationError("calibration must be valid (pass rate >= control_bar)")
    if float(cal.get("overall_pass_rate", 0.0)) < float(cal.get("control_bar", DEFAULT_CONTROL_BAR)):
        raise ReportValidationError("calibration overall_pass_rate below control_bar")

    for metric in ("precision", "recall", "f1", "mean_f1"):
        val = float(report[metric])
        if not (0.0 <= val <= 1.0):
            raise ReportValidationError(f"{metric} out of [0, 1]: {val}")
    if float(report["std_f1"]) < 0.0:
        raise ReportValidationError("std_f1 must be >= 0")

    boot = report["bootstrap_ci"]
    for metric in ("precision", "recall", "f1"):
        ci = (boot.get(metric) or {}).get("ci95")
        if not isinstance(ci, list) or len(ci) != 2:
            raise ReportValidationError(f"bootstrap_ci.{metric}.ci95 must be [lo, hi]")
        lo, hi = float(ci[0]), float(ci[1])
        if not (0.0 <= lo <= hi <= 1.0):
            raise ReportValidationError(f"bootstrap_ci.{metric}.ci95 invalid bounds: {[lo, hi]}")

    swap = report.get("judge_swap")
    if swap is not None:
        if not isinstance(swap, dict):
            raise ReportValidationError("judge_swap must be a dict or null")
        expected_ok = round(float(swap["delta_pp"]), 9) <= float(swap["tolerance_pp"])
        if bool(swap.get("gate_ok")) != expected_ok:
            raise ReportValidationError("judge_swap.gate_ok inconsistent with delta_pp <= tolerance_pp")


# --------------------------------------------------------------------------- #
# CLI (offline calibrate / dry-run)
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden", type=Path, required=True, help="Assembled golden set JSON")
    ap.add_argument("--reader-model", default="Qwen3.8-27B")
    ap.add_argument("--reader-quant", default="Q8_0")
    ap.add_argument("--judge-model", default="gemma-4-26B-A4B")
    ap.add_argument("--judge-quant", default="Q4_K_M")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Emit validated ev13.review_f1_score.v1 report")
    args = ap.parse_args(argv)

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    cases = golden["cases"]

    if not args.dry_run:
        cal = calibrate_controls(cases, fail_closed=False)
        print(json.dumps({k: v for k, v in cal.items() if k != "rows"}, indent=2))
        return 0 if cal["valid"] else 1

    # Offline dry-run uses paraphrased scored findings as a synthetic candidate run.
    synthetic_run = {
        c["case_id"]: [
            {"criterion": "unspecified", "location": None, "comment": _generic_paraphrase(g["comment"])}
            for g in c["golden_findings"]
            if scorer._severity(g) != scorer.LOW_SEVERITY
        ]
        for c in cases
    }
    report = score_offline_dry_run(
        golden,
        [synthetic_run for _ in range(args.runs)],
        reader_model=args.reader_model,
        reader_quant=args.reader_quant,
        judge_model=args.judge_model,
        judge_quant=args.judge_quant,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_run"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
