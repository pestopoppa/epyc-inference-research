"""Shared conversions for immutable nested values."""
import copy
import dataclasses
import json
from types import MappingProxyType
from typing import Any, Mapping


def freeze(value: Any, *, tuples: bool = True) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item, tuples=tuples) for key, item in value.items()})
    if isinstance(value, (list, tuple) if tuples else list):
        return tuple(freeze(item, tuples=tuples) for item in value)
    return value


def thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


def plain(value: Any, *, copy_scalars: bool = False) -> Any:
    if isinstance(value, Mapping):
        return {key: plain(item, copy_scalars=copy_scalars) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, copy_scalars=copy_scalars) for item in value]
    return copy.deepcopy(value) if copy_scalars else value


def plain_roundtrip(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: plain_roundtrip(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_roundtrip(item) for item in value]
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def freeze_copied(value: Any, *, freeze_sets: bool = False) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({copy.deepcopy(key): freeze_copied(item, freeze_sets=freeze_sets)
                                 for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_copied(item, freeze_sets=freeze_sets) for item in value)
    if freeze_sets and isinstance(value, set):
        return frozenset(freeze_copied(item, freeze_sets=freeze_sets) for item in value)
    return copy.deepcopy(value)


def thaw_copied(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {copy.deepcopy(key): thaw_copied(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_copied(item) for item in value]
    return copy.deepcopy(value)


def _serialize_value(value: Any) -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {key: _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    return value


def record_to_dict(obj: Any, **extra: Any) -> dict[str, Any]:
    """Serialize a dataclass instance by converting nested records, tuples, and mappings."""
    out = {field.name: _serialize_value(getattr(obj, field.name))
           for field in dataclasses.fields(obj)}
    out.update(extra)
    return out
