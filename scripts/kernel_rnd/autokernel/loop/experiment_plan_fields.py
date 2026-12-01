"""Plan-validation errors and field validators for experiment_plan.py, split verbatim from experiment_plan.py (code-budget split)."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from .. import schemas
from . import field_validation
from .immutable_values import thaw as _thaw  # noqa: F401

_SHA256 = schemas.SHA256_RE


class PlanValidationError(ValueError):
    """A versioned plan/evidence object violates its declared schema."""


class UnsupportedStoppingRule(PlanValidationError):
    """The stopping rule is well identified but has no implementation here."""


_V = field_validation.SchemaValidator(
    PlanValidationError, wording=": expected ", sha_via_text=True, finite_noun="finite number")
_exact, _text, _integer, _finite, _digest, _enum = (
    _V.exact, _V.text, _V.integer, _V.finite, _V.sha, _V.enum)


def _freeze(value: Any, label: str) -> Any:
    """Validate canonical JSON data and recursively make it immutable."""
    try:
        schemas.canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise PlanValidationError(f"{label}: {exc}") from exc
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item, f"{label}.{key}")
                                 for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{label}[]") for item in value)
    return value


def _strings(value: Any, label: str, *, allow_empty: bool = False,
             unique: bool = True) -> tuple[str, ...]:
    return _V.text_array(value, label, empty=allow_empty, unique=unique)
