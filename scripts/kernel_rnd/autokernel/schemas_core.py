"""Shared field types, canonical encoding, and check outcomes for AutoKernel."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


BACKENDS = frozenset({
    "llama_cpu", "llama_gpu", "whisper_stt", "qwentts_tts", "serving_runtime",
})


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


#: SHA-256 of no bytes at all. It is well-formed hex and it is what a caller that
#: hashed nothing gets, so it names an artifact that was never read.
_EMPTY_INPUT_SHA256 = hashlib.sha256(b"").hexdigest()


def is_placeholder_digest(value: Any) -> bool:
    """True when `value` is a well-formed hex digest that no measurement produced.

    A regex over `[0-9a-f]{40,64}` cannot tell a hash from a hand-typed filler,
    and the filler is the dangerous one: `0` * 64 in an anchor is a *claim* that
    an anchor was resolved, and every downstream reader — the champion view, the
    readiness reducer, a human reading the journal — takes it for one. An ABSENT
    anchor is loud; a fabricated anchor is silent and wrong.

    Deliberately narrow, so it never falsely accuses a real digest:
      * a string of ONE repeated hex character (`0`*64, `f`*64, `a`*40 …), which
        no hash function has ever emitted for a real input; and
      * the SHA-256 of the empty input.

    It is NOT a general "does this look random" heuristic — a digest is either a
    known filler or it is treated as measured.
    """
    if not isinstance(value, str):
        return False
    if not (_SHA256_RE.match(value) or _COMMIT_RE.match(value)):
        return False
    return len(set(value)) <= 1 or value == _EMPTY_INPUT_SHA256


# Field validators return the input and use the caller's exception type and label.
EVIDENCE_PRODUCERS = ("evaluator", "candidate", "actor", "unknown")
SHA256_RE = _SHA256_RE
COMMIT_RE = _COMMIT_RE


def _require_str(value: Any, label: str, *, error=ValueError) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error(f"{label}: expected a non-empty string, got {value!r}")
    return value


def _require_sha256(value: Any, label: str, *, error=ValueError) -> str:
    """A MEASURED sha256 digest. Well-formed hex is necessary and not sufficient."""
    if not isinstance(value, str) or not SHA256_RE.match(value):
        raise error(f"{label}: expected a lowercase sha256 hex digest, got {value!r}")
    if is_placeholder_digest(value):
        raise error(
            f"{label}: {value!r} is a placeholder digest, not a measured identity. A "
            "fabricated identity reads as a resolved one to every downstream reader, which "
            "is strictly worse than an absent one (correctness._validate_anchor_triple).")
    return value


def _require_commit(value: Any, label: str, *, error=ValueError) -> str:
    if not isinstance(value, str) or not COMMIT_RE.match(value):
        raise error(
            f"{label}: expected a full 40-hex git commit, got {value!r}. A short commit is "
            "ambiguous across a growing object store; the anchor must resolve to one tree")
    return value


def _require_abs_path(value: Any, label: str, *, error=ValueError) -> str:
    _require_str(value, label, error=error)
    if not value.startswith("/"):
        raise error(f"{label}: expected an absolute path, got {value!r}")
    return value


def _require_int(value: Any, label: str, *, minimum: int = 0, error=ValueError) -> int:
    """`bool` is not an int here: `True` as a token count is a type confusion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise error(f"{label}: expected an int, got {value!r}")
    if value < minimum:
        raise error(f"{label}: must be >= {minimum}, got {value!r}")
    return value


def _require_bool(value: Any, label: str, *, error=TypeError) -> bool:
    if not isinstance(value, bool):
        raise error(f"{label}: expected a bool, got {type(value).__name__}")
    return value


def _require_tuple(value: Any, label: str, *, error=TypeError) -> tuple:
    """A list is refused, not converted: a mutable field on a frozen record is a lie."""
    if not isinstance(value, tuple):
        raise error(f"{label}: expected a tuple, got {type(value).__name__}")
    return value


def _require_producer(value: Any, label: str, *, error=ValueError) -> str:
    if value not in EVIDENCE_PRODUCERS:
        raise error(f"{label}: {value!r} is not one of {list(EVIDENCE_PRODUCERS)}")
    return value


class require:
    """The field types. `require.sha256(v, "artifact.binary_sha256")`.

    A namespace, not a class — there is nothing to instantiate and nothing to
    subclass. It is spelled as a class so that `require.sha256` is one dotted
    name an AST audit can look for, and so the eight names cannot be imported
    individually into a module's own namespace where the origin stops showing.
    """

    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        raise TypeError(
            "`require` is a namespace of field types, not a class to instantiate")

    sha256 = staticmethod(_require_sha256)
    commit = staticmethod(_require_commit)
    str = staticmethod(_require_str)
    int = staticmethod(_require_int)
    abs_path = staticmethod(_require_abs_path)
    producer = staticmethod(_require_producer)
    bool = staticmethod(_require_bool)
    tuple = staticmethod(_require_tuple)


def canonical_json(obj: Any) -> str:
    """Serialise `obj` with deterministic key ordering, for content hashing.

    Raises rather than degrading, because every failure mode here silently
    produces a WRONG hash rather than no hash:
      * non-string dict keys — `{1: "a"}` and `{"1": "a"}` would otherwise
        serialise identically, so two distinct records would collide;
      * NaN/Infinity — not JSON, and `float("nan") != float("nan")` makes any
        record containing one unequal to its own round-trip;
      * non-JSON types — `json.dumps` default coercion is where a datetime or a
        set turns into an unstable repr.
    """
    _assert_canonicalizable(obj, "$")
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def canonical_bytes(obj: Any) -> bytes:
    """UTF-8 encoding of `canonical_json` — the exact bytes that get hashed."""
    return canonical_json(obj).encode("utf-8")


def content_hash(obj: Any) -> str:
    """SHA-256 (hex) over the canonical encoding of `obj`."""
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _assert_canonicalizable(obj: Any, path: str) -> None:
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"{path}: non-finite float is not canonicalizable: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path}: dict keys must be strings for a stable content hash, "
                    f"got {type(key).__name__} {key!r}"
                )
            _assert_canonicalizable(value, f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        # tuple is rejected below on purpose: it round-trips to a list, so a
        # record built with tuples would not equal its own reload.
        if isinstance(obj, tuple):
            raise TypeError(f"{path}: tuple is not canonicalizable (use a list)")
        for i, value in enumerate(obj):
            _assert_canonicalizable(value, f"{path}[{i}]")
        return
    raise TypeError(f"{path}: {type(obj).__name__} is not canonicalizable")


PASS = "PASS"
FAIL = "FAIL"
COULD_NOT_CHECK = "COULD_NOT_CHECK"

# Higher severity dominates in Check.worst_of.
OUTCOME_SEVERITY = {PASS: 0, COULD_NOT_CHECK: 1, FAIL: 2}

EMPTY_CHECK_VECTOR_REASON = (
    "no checks were supplied: an empty check vector is COULD_NOT_CHECK, never PASS "
    "— a verdict derived from zero evidence is a fail-open, not a clean result"
)


@dataclass(frozen=True)
class Check:
    """A checker verdict. `COULD_NOT_CHECK` is a third outcome, not a soft pass."""

    outcome: str
    reasons: tuple = ()

    def __post_init__(self) -> None:
        if self.outcome not in (PASS, FAIL, COULD_NOT_CHECK):
            raise ValueError(f"invalid check outcome: {self.outcome!r}")

    @property
    def passed(self) -> bool:
        """True only for PASS. COULD_NOT_CHECK is deliberately falsy here."""
        return self.outcome == PASS

    @classmethod
    def worst_of(cls, checks: Iterable["Check"]) -> "Check":
        """FAIL > COULD_NOT_CHECK > PASS. An EMPTY vector is COULD_NOT_CHECK, never PASS.

        The empty case is the reason this exists. Nine of the eleven hand-written
        reducers in this package returned PASS from zero sub-checks, and
        `evaluator/api.py` names that failure in its own prose — *"an empty gate
        list derives to PASS and that is a fail-open verdict"* — in a module whose
        own reducer did exactly that. Zero evidence is not agreement; it is the
        third outcome.

        FAIL dominating COULD_NOT_CHECK is deliberate and is NOT a conflation:
        every non-PASS sub-reason is carried through PREFIXED WITH ITS OWN
        OUTCOME, so the combined record still says which sub-check failed and
        which merely could not be evaluated. Reasons attached to a PASS sub-check
        are dropped — a PASS carries no finding, and letting its prose ride along
        would make the reason list unattributable.

        A non-`Check` element RAISES rather than being coerced or skipped: a
        reducer that silently ignored a foreign object would report PASS for a
        vector it never actually reduced.

        `checks` is consumed exactly once, so a generator is fine — emptiness is
        detected by iteration, never by `len()` or truthiness.
        """
        outcome = PASS
        reasons: list = []
        saw_one = False
        for chk in checks:
            if not isinstance(chk, Check):
                raise TypeError(
                    f"worst_of takes schemas.Check values, got {type(chk).__name__}"
                )
            saw_one = True
            if chk.outcome == PASS:
                continue
            if OUTCOME_SEVERITY[chk.outcome] > OUTCOME_SEVERITY[outcome]:
                outcome = chk.outcome
            reasons.extend(f"[{chk.outcome}] {r}" for r in chk.reasons)
        if not saw_one:
            return cls(COULD_NOT_CHECK, (EMPTY_CHECK_VECTOR_REASON,))
        return cls(outcome, tuple(reasons))
