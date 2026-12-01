"""Shared schema field checks with caller-specific validation errors."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def exact(obj: Mapping[str, Any], fields: set[str], label: str, error: type[ValueError]) -> None:
    if not isinstance(obj, Mapping):
        raise error(f"{label}: expected object")
    missing, extra = fields - set(obj), set(obj) - fields
    if missing or extra:
        parts = []
        if missing:
            parts.append("missing " + ", ".join(sorted(missing)))
        if extra:
            parts.append("unknown " + ", ".join(sorted(extra)))
        raise error(f"{label}: {'; '.join(parts)}")


def canonical_json(value: Any, error: type[Exception], message: str, *,
                   detail: bool = False, ensure_ascii: bool = True) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=ensure_ascii, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise error(f"{message}: {exc}" if detail else message) from exc


def require_sha256(value: str, label: str, error: type[Exception], *,
                   article: str = "", wording: str = " must be ") -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
            char not in "0123456789abcdef" for char in value):
        raise error(f"{label}{wording}{article}lowercase SHA-256")
    return value


def text_array(value: Any, label: str, error: type[Exception], text, *, empty: bool, unique: bool) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise error(f"{label}: expected array")
    items = tuple(text(item, f"{label}[]") for item in value)
    if not empty and not items:
        raise error(f"{label}: must not be empty")
    if unique and len(set(items)) != len(items):
        raise error(f"{label}: duplicate identifiers")
    return items


def text_field(value: Any, label: str, error: type[Exception], *, nullable: bool, wording: str,
               noun: str = "non-empty text", no_nul: bool = False, strip: bool = True,
               max_len: int | None = None) -> str | None:
    if value is None and nullable:
        return None
    if (not isinstance(value, str) or (not value.strip() if strip else not value)
            or (no_nul and "\0" in value) or (max_len is not None and len(value) > max_len)):
        raise error(f"{label}{wording}{noun}")
    return value


def integer_field(value: Any, label: str, error: type[Exception], *, minimum: int, wording: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise error(f"{label}{wording}integer >= {minimum}")
    return value


def unique_texts(value: Any, label: str, error: type[Exception], text) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise error(f"{label} must be an array")
    result = tuple(text(item, f"{label}[]") for item in value)
    if len(result) != len(set(result)):
        raise error(f"{label} contains duplicates")
    return tuple(str(item) for item in result)


def canonical_utf8(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_str(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_bytes_utf8(value: Any) -> bytes:
    return canonical_str(value).encode("utf-8")


def canonical_digest(value: Any, *, ensure_ascii: bool = False, allow_nan: bool = False) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=ensure_ascii, allow_nan=allow_nan).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def file_sha256(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class SchemaValidator:
    """Schema-field validators bound to one caller exception type and wording style."""

    def __init__(self, error: type[Exception], *, wording: str = " must be ",
                 text_noun: str = "non-empty text", no_nul: bool = False, strip: bool = True,
                 sha_article: str = "", sha_via_text: bool = False,
                 canonical_msg: str = "value is not canonical JSON",
                 canonical_detail: bool = False, canonical_ascii: bool = True,
                 closed_msg: str = " has missing or unknown fields", closed_copy: bool = False,
                 int_wording: str | None = None, pos_msg: str = "a positive integer",
                 seq_noun: str = "an array", finite_noun: str = "a finite number",
                 max_text_len: int | None = None):
        self.error = error
        self.wording = wording
        self.text_noun = text_noun
        self.no_nul = no_nul
        self.strip = strip
        self.sha_article = sha_article
        self.sha_via_text = sha_via_text
        self.canonical_msg = canonical_msg
        self.canonical_detail = canonical_detail
        self.canonical_ascii = canonical_ascii
        self.closed_msg = closed_msg
        self.closed_copy = closed_copy
        self.int_wording = wording if int_wording is None else int_wording
        self.pos_msg = pos_msg
        self.seq_noun = seq_noun
        self.finite_noun = finite_noun
        self.max_text_len = max_text_len

    def canonical(self, value: Any) -> bytes:
        return canonical_json(value, self.error, self.canonical_msg,
                              detail=self.canonical_detail, ensure_ascii=self.canonical_ascii)

    def digest(self, value: Any) -> str:
        return hashlib.sha256(self.canonical(value)).hexdigest()

    def text(self, value: Any, label: str, maximum: int | None = None, *, nullable: bool = False) -> Any:
        return text_field(value, label, self.error, nullable=nullable, wording=self.wording,
                          noun=self.text_noun, no_nul=self.no_nul, strip=self.strip,
                          max_len=self.max_text_len if maximum is None else maximum)

    def iso_tz(self, value: Any, label: str, *, iso_msg: str = "must be ISO-8601",
               tz_msg: str = "must include timezone") -> str:
        value = self.text(value, label)
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise self.error(f"{label} {iso_msg}") from exc
        if parsed.tzinfo is None:
            raise self.error(f"{label} {tz_msg}")
        return value

    def sha(self, value: Any, label: str) -> str:
        if self.sha_via_text:
            value = self.text(value, label)
        return require_sha256(value, label, self.error, article=self.sha_article, wording=self.wording)

    def integer(self, value: Any, label: str, minimum: int = 0) -> int:
        return integer_field(value, label, self.error, minimum=minimum, wording=self.int_wording)

    def positive(self, value: Any, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise self.error(f"{label}{self.wording}{self.pos_msg}")
        return value

    def finite(self, value: Any, label: str, *, positive: bool = False,
               minimum: float | None = None) -> float:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or (positive and float(value) <= 0)
                or (minimum is not None and float(value) < minimum)):
            suffix = (f" >= {minimum}" if minimum is not None else
                      (" and positive" if positive else ""))
            raise self.error(f"{label}{self.wording}{self.finite_noun}{suffix}")
        return float(value)

    def exact(self, obj: Mapping[str, Any], fields: set[str], label: str) -> None:
        exact(obj, fields, label, self.error)

    def closed(self, value: Any, fields: set[str] | frozenset[str], label: str) -> Any:
        if not isinstance(value, Mapping) or set(value) != set(fields):
            raise self.error(f"{label}{self.closed_msg}")
        return dict(value) if self.closed_copy else value

    def object_dict(self, value: Any, label: str) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise self.error(f"{label}{self.wording}an object")
        return dict(value)

    def string_mapping(self, value: Any, label: str, *, check_canonical: bool = True) -> Mapping[str, Any]:
        if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
            raise self.error(f"{label}{self.wording}an object with string keys")
        if check_canonical:
            self.canonical(value)
        return value

    def sequence(self, value: Any, label: str) -> Sequence[Any]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise self.error(f"{label}{self.wording}{self.seq_noun}")
        return value

    def texts(self, value: Any, label: str, *, nonempty: bool = False) -> tuple[str, ...]:
        result = tuple(self.text(item, f"{label}[]") for item in self.sequence(value, label))
        if nonempty and not result:
            raise self.error(f"{label} must not be empty")
        if len(result) != len(set(result)):
            raise self.error(f"{label} contains duplicates")
        return result

    def unique_texts(self, value: Any, label: str) -> tuple[str, ...]:
        return unique_texts(value, label, self.error, self.text)

    def text_array(self, value: Any, label: str, *, empty: bool = False, unique: bool = True) -> tuple[str, ...]:
        return text_array(value, label, self.error, self.text, empty=empty, unique=unique)

    def enum(self, value: Any, choices: Any, label: str) -> str:
        result = self.text(value, label)
        if result not in choices:
            raise self.error(f"{label}: unsupported {result!r}")
        return result

    def plain_json(self, value: Any, *, key_msg: str = "JSON objects require non-empty text keys",
                   value_msg: str = "values must be finite canonical JSON") -> Any:
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) or not key for key in value):
                raise self.error(key_msg)
            return {key: self.plain_json(item, key_msg=key_msg, value_msg=value_msg)
                    for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.plain_json(item, key_msg=key_msg, value_msg=value_msg) for item in value]
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        raise self.error(value_msg)
