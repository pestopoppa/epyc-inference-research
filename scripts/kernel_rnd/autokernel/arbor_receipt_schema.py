"""Thin AutoKernel-side mirror of the AKX Arbor receipt v2 schema.

Canonical implementation lives in ``epyc-orchestrator:src/autopilot_core/arbor_receipt.py``
(``AKX-ARBOR-RECEIPT-AND-ATTRIBUTION-1``). This module only loads it and adds a
legacy-row adapter. Pure offline: it never launches kernels (op-ak-hold
``launch_only: true``).

Resolution order for the canonical module:
1. ``src.autopilot_core.arbor_receipt`` if already importable;
2. ``$EPYC_ORCHESTRATOR_ROOT/src/autopilot_core/arbor_receipt.py``;
3. ``/mnt/raid0/llm/epyc-orchestrator/src/autopilot_core/arbor_receipt.py``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

_DEFAULT_ROOT = "/mnt/raid0/llm/epyc-orchestrator"
_REL = Path("src/autopilot_core/arbor_receipt.py")


def _load_canonical() -> ModuleType:
    try:
        from src.autopilot_core import arbor_receipt  # type: ignore[import-not-found]

        return arbor_receipt
    except ImportError:
        pass
    root = os.environ.get("EPYC_ORCHESTRATOR_ROOT", _DEFAULT_ROOT)
    path = Path(root) / _REL
    if not path.is_file():
        raise ImportError(f"canonical arbor_receipt not found at {path}; set EPYC_ORCHESTRATOR_ROOT")
    name = "_akx_arbor_receipt_canonical"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


_core = _load_canonical()

SCHEMA_ID = _core.SCHEMA_ID
OUTCOMES = _core.OUTCOMES
ATTRIBUTIONS = _core.ATTRIBUTIONS
DISCLOSURE_FIELDS = _core.DISCLOSURE_FIELDS
QUARANTINED_SOURCES = _core.QUARANTINED_SOURCES
ArborReceipt = _core.ArborReceipt
BanditArm = _core.BanditArm
ReceiptValidationError = _core.ReceiptValidationError
validate_receipt = _core.validate_receipt
parse_receipt = _core.parse_receipt
confirm_with_e2e = _core.confirm_with_e2e
is_promotable = _core.is_promotable
merged_only_evidence = _core.merged_only_evidence
bandit_update = _core.bandit_update

# Legacy AutoKernel status strings -> (outcome, default attribution).
_LEGACY_STATUS = {
    "win": ("WIN", None),
    "improved": ("WIN", None),
    "loss": ("LOSS", "candidate"),
    "regressed": ("LOSS", "candidate"),
    "incorrect": ("LOSS", "candidate"),
    "neutral": ("NEUTRAL", None),
    "no_change": ("NEUTRAL", None),
    "infra_error": ("NOT_MEASURED", "env"),
    "harness_error": ("NOT_MEASURED", "harness"),
    "timeout": ("NOT_MEASURED", "unknown"),
    "error": ("NOT_MEASURED", "unknown"),
}


def from_legacy_row(row: Mapping[str, Any], **v2_fields: Any) -> dict[str, Any]:
    """Map a legacy AKX row (``status`` string) onto a v2 receipt dict.

    Disclosure / stack-pin / falsification fields are never invented: they must
    be supplied via ``row`` or ``v2_fields`` or :func:`validate_receipt` rejects
    the result. Unknown legacy statuses map to NOT_MEASURED/unknown so they can
    never count against (or for) a candidate.
    """
    out: dict[str, Any] = {k: v for k, v in row.items() if k != "status"}
    out.update(v2_fields)
    out.setdefault("schema", SCHEMA_ID)
    status = str(row.get("status", "")).strip().lower()
    outcome, attr = _LEGACY_STATUS.get(status, ("NOT_MEASURED", "unknown"))
    out.setdefault("outcome", outcome)
    out.setdefault("failure_attribution", attr)
    if out["outcome"] == "NOT_MEASURED":
        out["metrics"] = {}
    out.setdefault("evidence_scope", "microbench")
    out.setdefault("promotion_status", "provisional" if out["outcome"] == "WIN" else "none")
    return out


__all__ = [
    "ATTRIBUTIONS",
    "DISCLOSURE_FIELDS",
    "OUTCOMES",
    "QUARANTINED_SOURCES",
    "SCHEMA_ID",
    "ArborReceipt",
    "BanditArm",
    "ReceiptValidationError",
    "bandit_update",
    "confirm_with_e2e",
    "from_legacy_row",
    "is_promotable",
    "merged_only_evidence",
    "parse_receipt",
    "validate_receipt",
]
