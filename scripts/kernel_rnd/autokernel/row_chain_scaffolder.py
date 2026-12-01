#!/usr/bin/env python3
"""AKPL-P2: Row-chain scaffolder, owner publish manifest, and cap/rule-change successor emitter.

Offline, deterministic, zero-inference implementation of AutoKernel parallel loop P2
(``docs/design/autokernel-parallel-loop.md`` §4) living outside ``loop/`` (+0 ``loop/`` LOC)
and leaving ``scripts/coordination/**`` completely untouched (D9-safe):

1. **``CandidateRecord`` Schema (``epyc.akpl.candidate_record.v1``):**
   Captures candidate ID, base champion commit, candidate commit + patch SHA-256,
   target surface (``mi210_gpu``, ``mi210_half_gpu``, ``cpu_48t``, ``cpu_24t``, ``cpu_96t``),
   model/recipe, experimental target tree/branch, feature list enforcing the V6R-4b / OP-58 /
   DS41-C116 ``one feature per commit + test`` presence gate, and optional cap/rule overrides.
   Fails closed on frozen production trees/branches/stores or missing feature tests.
2. **4-Stage Chain Scaffolder (``scaffold_candidate_chain``):**
   Deterministically scaffolds ``build -> oracle -> timing -> fold_check`` row specs
   (``epyc.row.v3``) sharing ``lineage_id``, strict ``gate:`` dependency edges, ``supersedes``
   pointers over prior attempts, empirical ``estimate_s`` + ``overrun_threshold_s`` resolved
   from ``akpl_p0_estimate_table.json``, and an explicit ``owner_publish_manifest.json``
   with verified acyclic DAG, content SHA-256 digests, and single-command publish preview.
   **NEVER auto-publishes** (``publish_approved=False`` fail-closed default).
3. **Cap/Rule-Change Successor Emitter (``emit_successor_row``):**
   Deterministically bumps attempt/revision ID (``-r2``, ``-r3``, ...), binds
   ``supersedes: prior_row_id`` + transitive ``supersedes_chain``, preserves ``lineage_id``
   and ``gate:`` deps, stamps ``supersede_reason`` + ``rule_diff``, recomputes
   ``overrun_threshold_s``, and fails closed on any dangling dependency or cycle.
4. **End-to-End Management-Session ``C27`` Dry-Run & ``AKPL-P1`` Compatibility Check:**
   Drives a real ``C27-r3`` fold-check candidate through ``build -> oracle -> timing ->
   fold_check``, simulated cap/rule-change successor emission, and ``akpl_p1_gate_evaluator``
   compatibility verification with zero inference and zero writes outside the target ``out_dir``.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Mapping

if __package__:
    from .history_replay import akpl_p0_estimate_from_history as akpl_p0
    from .history_replay import akpl_p1_gate_evaluator as akpl_p1
else:  # pragma: no cover - direct script execution
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from history_replay import akpl_p0_estimate_from_history as akpl_p0
    from history_replay import akpl_p1_gate_evaluator as akpl_p1

# ---------------------------------------------------------------------------
# Canonical Schemas, Constants, and Safety Boundaries
# ---------------------------------------------------------------------------

CANDIDATE_RECORD_SCHEMA = "epyc.akpl.candidate_record.v1"
ROW_SPEC_SCHEMA = "epyc.row.v3"
OWNER_PUBLISH_MANIFEST_SCHEMA = "epyc.akpl.owner_publish_manifest.v1"
SUCCESSOR_EVENT_SCHEMA = "epyc.akpl.successor_event.v1"
DRY_RUN_SUMMARY_SCHEMA = "epyc.akpl.p2_dry_run.v1"

STAGE_ORDER: tuple[str, ...] = ("build", "oracle", "timing", "fold_check")
CURRENT_ERA = "E22-cpu-membw-ddr5-5600-20261129"
MIN_ESTIMATE_S = 300
DEFAULT_OVERRUN_FACTOR = float(akpl_p0.OVERRUN_FACTOR)
DEFAULT_ESTIMATE_TABLE_PATH = Path(akpl_p0.DEFAULT_ESTIMATE_TABLE_PATH)
DEFAULT_PUBLISH_CMD = "python3 scripts/coordination/rowflow/publish_row.py"

# Frozen production kernel trees/stores and branches that must NEVER be targeted.
FROZEN_PRODUCTION_PATHS: tuple[str, ...] = (
    "/mnt/raid0/llm/llama.cpp",
    "/mnt/raid0/llm/whisper.cpp",
    "/mnt/raid0/llm/qwentts.cpp",
    "/mnt/raid0/llm/kernels/production",
    "repos/epyc-llama",
    "repos/epyc-whisper",
    "repos/epyc-qwentts",
    "kernels/production",
)
FROZEN_PRODUCTION_BRANCHES: frozenset[str] = frozenset({
    "production-consolidated-v10",
    "production-consolidated-v9",
    "production-consolidated-v8",
    "production-speech-v1",
})
_FROZEN_BRANCH_RX = re.compile(r"^production-(?:consolidated|speech)-v\d+$", re.I)

_GIT_SHA_RX = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_HEX_RX = re.compile(r"^[0-9a-f]{64}$")
_DATE_RX = re.compile(r"^20\d{6}$")
_REV_ID_RX = re.compile(r"^(?P<base>.+?)(?:-r(?P<rev>\d+))?$")
_PLACEHOLDER_TESTS = frozenset({"", "none", "n/a", "na", "tbd", "todo", "null", "placeholder"})

ALLOWED_RULE_CHANGE_KEYS: frozenset[str] = frozenset({
    "decision_rule",
    "gate_ids",
    "policy_thresholds",
    "futility",
    "keep_rule",
    "stop_rule",
    "admission_class",
    "timing",
    "regions",
    "resumable",
})

ALLOWED_CAP_OVERRIDE_KEYS: frozenset[str] = frozenset({
    "estimate_s",
    "max_window_s",
    "min_window_s",
    "overrun_factor",
    "units",
    "unit_key",
    "family_hint",
    "pairs",
})


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class CandidateValidationError(ValueError):
    """Raised when a CandidateRecord fails schema or invariant validation."""


class FrozenProductionTargetError(CandidateValidationError):
    """Raised when a candidate targets a frozen production kernel tree, store, or branch."""


class FeatureGateError(CandidateValidationError):
    """Raised when V6R-4b / DS41-C116 one-feature-per-commit + test gate fails."""


class DagValidationError(ValueError):
    """Raised when a row-chain dependency DAG is cyclic or malformed."""


class DanglingDependencyError(DagValidationError):
    """Raised when any ``gate:`` or ``depends_on`` edge references a missing node."""


class PublishApprovalRequiredError(PermissionError):
    """Raised when publish execution is attempted without explicit owner approval."""


# ---------------------------------------------------------------------------
# Surface Registry (Post-2026-11-29 DDR5-5600 + PCIe-local q1 GPU host lane)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceSpec:
    name: str
    lane: str
    backend: str
    device: str
    regions: str
    oracle_regions: str
    shape: str
    declared_threads: int
    timing: str
    admission_class: str
    requires_quiet_host: bool
    bandwidth_era: str = CURRENT_ERA


SURFACE_SPECS: dict[str, SurfaceSpec] = {
    "mi210_gpu": SurfaceSpec(
        name="mi210_gpu",
        lane="gpu",
        backend="gpu",
        device="mi210",
        regions="mi210_0,40-47,136-143",
        oracle_regions="mi210_0,136-143",
        shape="gpu-q1",
        declared_threads=8,
        timing="ak-keep-gate",
        admission_class="block-timing-quiet",
        requires_quiet_host=False,
    ),
    "mi210_half_gpu": SurfaceSpec(
        name="mi210_half_gpu",
        lane="gpu",
        backend="gpu",
        device="mi210",
        regions="mi210_0,0-47",
        oracle_regions="mi210_0,136-143",
        shape="half-gpu",
        declared_threads=48,
        timing="ak-keep-gate",
        admission_class="block-timing-quiet",
        requires_quiet_host=False,
    ),
    "cpu_48t": SurfaceSpec(
        name="cpu_48t",
        lane="cpu",
        backend="cpu",
        device="cpu",
        regions="q2,q3",
        oracle_regions="q2,q3",
        shape="half-cpu",
        declared_threads=48,
        timing="bench",
        admission_class="block-timing-quiet",
        requires_quiet_host=False,
    ),
    "cpu_24t": SurfaceSpec(
        name="cpu_24t",
        lane="cpu",
        backend="cpu",
        device="cpu",
        regions="any-of q0,q2,q3",
        oracle_regions="any-of q0,q2,q3",
        shape="quarter",
        declared_threads=24,
        timing="bench",
        admission_class="block-timing-quiet",
        requires_quiet_host=False,
    ),
    "cpu_96t": SurfaceSpec(
        name="cpu_96t",
        lane="cpu",
        backend="cpu",
        device="cpu",
        regions="q0,q1,q2,q3",
        oracle_regions="q0,q1,q2,q3",
        shape="host",
        declared_threads=96,
        timing="bench",
        admission_class="block-timing-quiet",
        requires_quiet_host=True,
    ),
}

# Build stage always stays on clean CPU quarters, never touching MI210 q1 host threads.
BUILD_REGIONS = "any-of q0,q2,q3"
BUILD_SHAPE = "quarter"
BUILD_THREADS = 24

# Empirical reference families present in akpl_p0_estimate_table.json (n >= 3).
STAGE_ESTIMATE_REF_FAMILIES: dict[tuple[str, str], tuple[str, ...]] = {
    ("build", "gpu"): ("ak-dtree-build-gpu", "ak-asm-h14h15-build", "ak-asm-h1h7-build", "fa-ck-hd256-build"),
    ("build", "cpu"): ("ak-asm-h10-build", "ak-asm-h14h15-build", "ak-asm-h1h7-build", "ak-dtree-build-gpu"),
    ("oracle", "gpu"): (
        "ak-c22-df2-devhandoff-gate-gpu",
        "ak-rsreplay-gate-gpu",
        "ak-c22-q8wt-gate-gpu",
        "ak-dtree-batch-identity-gpu",
    ),
    ("oracle", "cpu"): (
        "ak-rsreplay-gate-q38fn-cpu",
        "ak-q38fn-cpu-gemv2-gate",
        "ak-q38fn-nongemv-gate-d1k-cpu",
    ),
    ("timing", "gpu"): (
        "ak-gdn-fused-served-27b-gpu",
        "ak-mmid-split16-gpu",
        "ak-dtree-batch-27b-gpu",
    ),
    ("timing", "cpu"): (
        "ak-q38fn-draftwin-c22-cpu",
        "ak-cpu-aa-calibration-q",
        "ak-q38fn-cpu-gdnproj-fuse",
    ),
    ("fold_check", "gpu"): ("c17-fold-gpu",),
    ("fold_check", "cpu"): ("c15-fold-cpu", "c12-cpu-validate"),
}

STAGE_DEFAULT_UNIT_KEY: dict[str, str] = {
    "build": "files",
    "oracle": "op",
    "timing": "unit_id",
    "fold_check": "unit",
}

STAGE_FALLBACK_S: dict[tuple[str, str], int] = {
    ("build", "gpu"): 420,
    ("build", "cpu"): 360,
    ("oracle", "gpu"): 1200,
    ("oracle", "cpu"): 2400,
    ("timing", "gpu"): 1800,
    ("timing", "cpu"): 3600,
    ("fold_check", "gpu"): 3600,
    ("fold_check", "cpu"): 7200,
}


# ---------------------------------------------------------------------------
# Small Pure Utilities
# ---------------------------------------------------------------------------


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _slug(text: str, *, max_len: int = 44) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return s[:max_len].strip("-") or "cand"


def _is_finite_pos(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) > 0.0


def _is_finite_nonneg(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) >= 0.0


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-akpl-p2")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def is_frozen_production_path(path_str: str | None) -> bool:
    """Return True if ``path_str`` (normalized or resolved symlink) targets a frozen production tree/store.

    Uses exact path-component boundary checks so ``/mnt/raid0/llm/llama.cpp-experimental`` is allowed
    while ``/mnt/raid0/llm/llama.cpp`` and ``/mnt/raid0/llm/llama.cpp/build`` are refused.
    """
    if not path_str or not isinstance(path_str, str):
        return False
    raw = path_str.strip()
    if not raw:
        return False
    norm = os.path.normpath(raw).replace("\\", "/")
    candidates = [norm]
    if os.path.exists(raw) or os.path.islink(raw):
        try:
            candidates.append(os.path.realpath(raw).replace("\\", "/"))
        except OSError:
            pass
    for cand in candidates:
        for frozen in FROZEN_PRODUCTION_PATHS:
            fnorm = os.path.normpath(frozen).replace("\\", "/")
            if fnorm.startswith("/"):
                if cand == fnorm or cand.startswith(fnorm + "/"):
                    return True
            else:
                if cand == fnorm or cand.startswith(fnorm + "/") or ("/" + fnorm + "/") in (cand + "/"):
                    return True
    return False


def is_frozen_production_branch(branch: str | None) -> bool:
    """Return True if ``branch`` matches any frozen production kernel branch."""
    if not branch or not isinstance(branch, str):
        return False
    b = branch.strip()
    if b in FROZEN_PRODUCTION_BRANCHES:
        return True
    return bool(_FROZEN_BRANCH_RX.match(b))


def bump_revision_id(row_id: str) -> tuple[str, int]:
    """Deterministically bump a row ID's revision suffix: ``foo -> foo-r2 -> foo-r3``."""
    rid = str(row_id or "").strip()
    if not rid:
        raise ValueError("row_id must be non-empty")
    m = _REV_ID_RX.match(rid)
    assert m is not None
    cur_rev = int(m.group("rev") or 1)
    nxt_rev = cur_rev + 1
    return f"{m.group('base')}-r{nxt_rev}", nxt_rev


def revision_of_id(row_id: str) -> int:
    m = _REV_ID_RX.match(str(row_id or "").strip())
    return int(m.group("rev") or 1) if m else 1


# ---------------------------------------------------------------------------
# Part 1: CandidateRecord Schema (epyc.akpl.candidate_record.v1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureCommit:
    """One atomic feature commit plus its mandatory test target(s) (V6R-4b / DS41-C116)."""

    feature_id: str
    commit_sha: str
    test_targets: tuple[str, ...]
    subject: str = ""
    patch_sha256: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureCommit:
        if not isinstance(data, Mapping):
            raise FeatureGateError("each feature entry must be a mapping")
        fid = str(data.get("feature_id") or "").strip()
        sha = str(data.get("commit_sha") or "").strip().lower()
        raw_tests = data.get("test_targets")
        if raw_tests is None and "test_target" in data:
            raw_tests = [data["test_target"]]
        elif raw_tests is None and "test_files" in data:
            raw_tests = data["test_files"]
        if isinstance(raw_tests, str):
            raw_tests = [raw_tests]
        if not isinstance(raw_tests, (list, tuple)):
            tests: tuple[str, ...] = ()
        else:
            tests = tuple(str(t).strip() for t in raw_tests if str(t).strip())
        subj = str(data.get("subject") or "").strip()
        psha = data.get("patch_sha256")
        psha_str = str(psha).strip().lower() if psha is not None and str(psha).strip() else None
        return cls(
            feature_id=fid,
            commit_sha=sha,
            test_targets=tests,
            subject=subj,
            patch_sha256=psha_str,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "feature_id": self.feature_id,
            "commit_sha": self.commit_sha,
            "test_targets": list(self.test_targets),
        }
        if self.subject:
            out["subject"] = self.subject
        if self.patch_sha256 is not None:
            out["patch_sha256"] = self.patch_sha256
        return out


@dataclass(frozen=True)
class CandidateRecord:
    """Canonical ``epyc.akpl.candidate_record.v1`` input to the P2 chain scaffolder."""

    candidate_id: str
    base_champion_commit: str
    candidate_commit: str
    patch_sha256: str
    target_surface: str
    model: str
    recipe: dict[str, Any]
    features: tuple[FeatureCommit, ...]
    target_tree: str = "/mnt/raid0/llm/llama.cpp-experimental"
    target_branch: str = "llama.cpp-experimental"
    kernel_store: str | None = None
    hypothesis_id: str = ""
    predicted_effect: str = "unstated"
    handoff: str = "handoffs/active/churn-pipeline.md"
    owner: str = "autokernel"
    date: str = "20261201"
    lineage_id: str = ""
    era: str = CURRENT_ERA
    cap_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    rule_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    prior_row_ids: dict[str, str] = field(default_factory=dict)
    prior_evidence: dict[str, list[str]] = field(default_factory=dict)
    schema: str = CANDIDATE_RECORD_SCHEMA

    def __post_init__(self) -> None:
        if not self.hypothesis_id:
            object.__setattr__(self, "hypothesis_id", self.candidate_id)
        if not self.lineage_id and self.candidate_id and self.patch_sha256:
            lin = f"lin-{_slug(self.candidate_id, max_len=36)}-{self.patch_sha256[:12]}"
            object.__setattr__(self, "lineage_id", lin)
        validate_candidate_record(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CandidateRecord:
        if not isinstance(data, Mapping):
            raise CandidateValidationError("candidate record must be a mapping")
        schema = str(data.get("schema") or CANDIDATE_RECORD_SCHEMA)
        if schema != CANDIDATE_RECORD_SCHEMA:
            raise CandidateValidationError(
                f"unsupported candidate schema {schema!r}; expected {CANDIDATE_RECORD_SCHEMA!r}"
            )
        raw_feats = data.get("features")
        if not isinstance(raw_feats, (list, tuple)):
            raise FeatureGateError("candidate.features must be a non-empty list of feature commits")
        feats = tuple(FeatureCommit.from_dict(f) for f in raw_feats)
        recipe = data.get("recipe")
        if not isinstance(recipe, Mapping):
            raise CandidateValidationError("candidate.recipe must be a mapping")
        return cls(
            schema=schema,
            candidate_id=str(data.get("candidate_id") or "").strip(),
            base_champion_commit=str(data.get("base_champion_commit") or "").strip().lower(),
            candidate_commit=str(data.get("candidate_commit") or "").strip().lower(),
            patch_sha256=str(data.get("patch_sha256") or "").strip().lower(),
            target_surface=str(data.get("target_surface") or "").strip(),
            model=str(data.get("model") or "").strip(),
            recipe=copy.deepcopy(dict(recipe)),
            features=feats,
            target_tree=str(data.get("target_tree") or "/mnt/raid0/llm/llama.cpp-experimental").strip(),
            target_branch=str(data.get("target_branch") or "llama.cpp-experimental").strip(),
            kernel_store=str(data["kernel_store"]).strip() if data.get("kernel_store") else None,
            hypothesis_id=str(data.get("hypothesis_id") or "").strip(),
            predicted_effect=str(data.get("predicted_effect") or "unstated").strip(),
            handoff=str(data.get("handoff") or "handoffs/active/churn-pipeline.md").strip(),
            owner=str(data.get("owner") or "autokernel").strip(),
            date=str(data.get("date") or "20261201").strip(),
            lineage_id=str(data.get("lineage_id") or "").strip(),
            era=str(data.get("era") or CURRENT_ERA).strip(),
            cap_overrides=copy.deepcopy(dict(data.get("cap_overrides") or {})),
            rule_overrides=copy.deepcopy(dict(data.get("rule_overrides") or {})),
            prior_row_ids=dict(data.get("prior_row_ids") or {}),
            prior_evidence={
                str(k): [str(x) for x in v]
                for k, v in (data.get("prior_evidence") or {}).items()
                if isinstance(v, (list, tuple))
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "candidate_id": self.candidate_id,
            "lineage_id": self.lineage_id,
            "base_champion_commit": self.base_champion_commit,
            "candidate_commit": self.candidate_commit,
            "patch_sha256": self.patch_sha256,
            "target_surface": self.target_surface,
            "model": self.model,
            "recipe": copy.deepcopy(self.recipe),
            "target_tree": self.target_tree,
            "target_branch": self.target_branch,
            "kernel_store": self.kernel_store,
            "hypothesis_id": self.hypothesis_id,
            "predicted_effect": self.predicted_effect,
            "handoff": self.handoff,
            "owner": self.owner,
            "date": self.date,
            "era": self.era,
            "features": [f.to_dict() for f in self.features],
            "cap_overrides": copy.deepcopy(self.cap_overrides),
            "rule_overrides": copy.deepcopy(self.rule_overrides),
            "prior_row_ids": dict(self.prior_row_ids),
            "prior_evidence": {k: list(v) for k, v in self.prior_evidence.items()},
        }


def _coerce_candidate(candidate: CandidateRecord | Mapping[str, Any]) -> CandidateRecord:
    if isinstance(candidate, CandidateRecord):
        validate_candidate_record(candidate)
        return candidate
    if isinstance(candidate, Mapping):
        return CandidateRecord.from_dict(candidate)
    raise CandidateValidationError(f"candidate must be CandidateRecord or Mapping, got {type(candidate).__name__}")


def validate_candidate_record(cand: CandidateRecord) -> None:
    """Fail-closed validation of schema, frozen-production boundaries, and one-feature-per-commit+test gate."""
    if cand.schema != CANDIDATE_RECORD_SCHEMA:
        raise CandidateValidationError(f"schema must be {CANDIDATE_RECORD_SCHEMA!r}, got {cand.schema!r}")
    if not cand.candidate_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,79}", cand.candidate_id):
        raise CandidateValidationError(f"invalid candidate_id: {cand.candidate_id!r}")
    if not _GIT_SHA_RX.fullmatch(cand.base_champion_commit):
        raise CandidateValidationError(
            f"base_champion_commit must be a 7-40 char lowercase git sha, got {cand.base_champion_commit!r}"
        )
    if not _GIT_SHA_RX.fullmatch(cand.candidate_commit):
        raise CandidateValidationError(
            f"candidate_commit must be a 7-40 char lowercase git sha, got {cand.candidate_commit!r}"
        )
    if not _SHA256_HEX_RX.fullmatch(cand.patch_sha256):
        raise CandidateValidationError(
            f"patch_sha256 must be a 64-char lowercase hex SHA-256 digest, got {cand.patch_sha256!r}"
        )
    if cand.target_surface not in SURFACE_SPECS:
        raise CandidateValidationError(
            f"unsupported target_surface {cand.target_surface!r}; supported: {sorted(SURFACE_SPECS)}"
        )
    if not cand.model:
        raise CandidateValidationError("candidate.model must be non-empty")
    if not isinstance(cand.recipe, Mapping) or not cand.recipe:
        raise CandidateValidationError("candidate.recipe must be a non-empty mapping")
    if not _DATE_RX.fullmatch(cand.date):
        raise CandidateValidationError(f"candidate.date must be YYYYMMDD, got {cand.date!r}")
    if not cand.owner:
        raise CandidateValidationError("candidate.owner must be non-empty")
    if not cand.lineage_id:
        raise CandidateValidationError("candidate.lineage_id must be non-empty")

    # 1. Frozen production tree / store / branch guard (fail-closed)
    for label, path_val in (
        ("target_tree", cand.target_tree),
        ("kernel_store", cand.kernel_store),
        ("recipe.target_tree", cand.recipe.get("target_tree")),
        ("recipe.kernel_store", cand.recipe.get("kernel_store")),
        ("recipe.llama_repo", cand.recipe.get("llama_repo")),
        ("recipe.build_dir", cand.recipe.get("build_dir")),
    ):
        if isinstance(path_val, str) and is_frozen_production_path(path_val):
            raise FrozenProductionTargetError(
                f"REFUSED: {label}={path_val!r} targets a FROZEN production kernel tree/store; "
                "all AKPL-P2 work must target llama.cpp-experimental / staged experimental builds"
            )
    for label, branch_val in (
        ("target_branch", cand.target_branch),
        ("recipe.branch", cand.recipe.get("branch")),
        ("recipe.target_branch", cand.recipe.get("target_branch")),
    ):
        if isinstance(branch_val, str) and is_frozen_production_branch(branch_val):
            raise FrozenProductionTargetError(
                f"REFUSED: {label}={branch_val!r} targets a FROZEN production branch; "
                "version past production on an experimental branch"
            )

    # 2. V6R-4b / OP-58 / DS41-C116 one-feature-per-commit + test presence gate
    if not cand.features:
        raise FeatureGateError(
            "REFUSED (V6R-4b / DS41-C116): candidate.features must contain at least one atomic feature commit"
        )
    seen_feature_ids: set[str] = set()
    seen_commits: dict[str, str] = {}
    for idx, feat in enumerate(cand.features):
        if not feat.feature_id:
            raise FeatureGateError(f"REFUSED: features[{idx}] missing feature_id")
        if feat.feature_id in seen_feature_ids:
            raise FeatureGateError(f"REFUSED: duplicate feature_id {feat.feature_id!r} in candidate.features")
        seen_feature_ids.add(feat.feature_id)
        if not _GIT_SHA_RX.fullmatch(feat.commit_sha):
            raise FeatureGateError(
                f"REFUSED: feature {feat.feature_id!r} has invalid commit_sha {feat.commit_sha!r}"
            )
        if feat.commit_sha in seen_commits:
            raise FeatureGateError(
                f"REFUSED (V6R-4b one-feature-per-commit): features {seen_commits[feat.commit_sha]!r} and "
                f"{feat.feature_id!r} share commit_sha {feat.commit_sha!r}; split into one commit per feature"
            )
        seen_commits[feat.commit_sha] = feat.feature_id
        if feat.patch_sha256 is not None and not _SHA256_HEX_RX.fullmatch(feat.patch_sha256):
            raise FeatureGateError(
                f"REFUSED: feature {feat.feature_id!r} has invalid patch_sha256 {feat.patch_sha256!r}"
            )
        valid_tests = [t for t in feat.test_targets if t.strip().lower() not in _PLACEHOLDER_TESTS]
        if not valid_tests:
            raise FeatureGateError(
                f"REFUSED (DS41-C116 test presence gate): feature {feat.feature_id!r} ({feat.commit_sha[:9]}) "
                "declares no valid test target/file"
            )

    # 3. Validate optional cap_overrides, rule_overrides, prior_row_ids
    for st, ov in cand.cap_overrides.items():
        if st not in STAGE_ORDER:
            raise CandidateValidationError(f"unknown stage in cap_overrides: {st!r}")
        if not isinstance(ov, Mapping):
            raise CandidateValidationError(f"cap_overrides[{st!r}] must be a mapping")
        bad_keys = sorted(set(ov) - ALLOWED_CAP_OVERRIDE_KEYS)
        if bad_keys:
            raise CandidateValidationError(f"disallowed keys in cap_overrides[{st!r}]: {bad_keys}")
        for num_k in ("estimate_s", "max_window_s", "min_window_s", "overrun_factor", "units", "pairs"):
            if num_k in ov and not _is_finite_pos(ov[num_k]):
                raise CandidateValidationError(
                    f"cap_overrides[{st!r}].{num_k} must be a finite positive number, got {ov[num_k]!r}"
                )

    for st, ov in cand.rule_overrides.items():
        if st not in STAGE_ORDER:
            raise CandidateValidationError(f"unknown stage in rule_overrides: {st!r}")
        if not isinstance(ov, Mapping):
            raise CandidateValidationError(f"rule_overrides[{st!r}] must be a mapping")
        bad_keys = sorted(set(ov) - ALLOWED_RULE_CHANGE_KEYS)
        if bad_keys:
            raise CandidateValidationError(f"disallowed keys in rule_overrides[{st!r}]: {bad_keys}")
        _validate_policy_thresholds_if_present(ov.get("policy_thresholds"), f"rule_overrides[{st!r}]")

    for st, prior_id in cand.prior_row_ids.items():
        if st not in STAGE_ORDER:
            raise CandidateValidationError(f"unknown stage in prior_row_ids: {st!r}")
        if not isinstance(prior_id, str) or not prior_id.strip():
            raise CandidateValidationError(f"prior_row_ids[{st!r}] must be a non-empty string")


def _validate_policy_thresholds_if_present(thresholds: Any, ctx: str) -> None:
    if thresholds is None:
        return
    if not isinstance(thresholds, Mapping):
        raise CandidateValidationError(f"{ctx}.policy_thresholds must be a mapping")
    for k, v in thresholds.items():
        if isinstance(v, (int, float, bool)):
            if isinstance(v, bool) or not math.isfinite(float(v)) or float(v) < 0.0:
                raise CandidateValidationError(f"{ctx}.policy_thresholds[{k!r}] invalid numeric threshold: {v!r}")


# ---------------------------------------------------------------------------
# Part 2: Estimate Resolution from AKPL-P0 Estimate Table
# ---------------------------------------------------------------------------


def _load_estimate_table(
    estimate_table: Mapping[str, Any] | Path | str | None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Return ``(table_doc, table_path_str, table_sha256)``."""
    if estimate_table is None:
        path = DEFAULT_ESTIMATE_TABLE_PATH
        if not path.is_file():
            return None, None, None
        doc = akpl_p0.load_estimate_table(path)
        if doc is None:
            return None, str(path), None
        return doc, str(path), _sha256_file(path)
    if isinstance(estimate_table, (Path, str)):
        path = Path(estimate_table)
        doc = akpl_p0.load_estimate_table(path)
        if doc is None:
            raise ValueError(f"invalid or missing AKPL-P0 estimate table at {path}")
        return doc, str(path), _sha256_file(path)
    if isinstance(estimate_table, Mapping):
        if estimate_table.get("schema") != akpl_p0.ESTIMATE_TABLE_SCHEMA:
            raise ValueError(
                f"estimate_table schema must be {akpl_p0.ESTIMATE_TABLE_SCHEMA!r}, "
                f"got {estimate_table.get('schema')!r}"
            )
        doc = dict(estimate_table)
        return doc, None, _sha256_bytes(_canonical_json_bytes(doc))
    raise TypeError(f"unsupported estimate_table type: {type(estimate_table).__name__}")


def resolve_stage_estimate(
    stage: str,
    row_id: str,
    surface: SurfaceSpec,
    table_doc: Mapping[str, Any] | None,
    *,
    cap_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve ``estimate_s`` and ``overrun_threshold_s`` from ``akpl_p0_estimate_table.json``.

    Priority:
      1. Explicit ``cap_override["estimate_s"]`` (still computes ``overrun_threshold_s``).
      2. ``akpl_p0.suggest_estimate_from_table`` using explicit ``family_hint`` or ``row_id``.
      3. ``akpl_p0.suggest_estimate_from_table`` using canonical stage reference families for ``(stage, backend)``.
      4. ``akpl_p0.suggest_estimate_from_table`` using stage ``unit_key``.
      5. Stage fallback (only when table is absent or lacks eligible buckets).
    """
    ov = cap_override or {}
    overrun_factor = float(ov.get("overrun_factor", DEFAULT_OVERRUN_FACTOR))
    units = int(ov["units"]) if "units" in ov else None
    unit_key = str(ov.get("unit_key") or STAGE_DEFAULT_UNIT_KEY[stage])
    family_hint = str(ov["family_hint"]).strip() if ov.get("family_hint") else None

    if "estimate_s" in ov:
        est = max(MIN_ESTIMATE_S, math.ceil(float(ov["estimate_s"])))
        ov_thr = akpl_p0.overrun_threshold_s(est, factor=overrun_factor)
        assert ov_thr is not None
        return {
            "estimate_s": est,
            "overrun_threshold_s": int(ov_thr),
            "overrun_factor": overrun_factor,
            "estimate_source": "cap_override",
            "estimate_justification": f"explicit cap_override estimate_s={est} s (overrun>{ov_thr}s)",
            "unit_key": unit_key,
            "history_n": None,
            "history_p50_s": None,
            "history_p75_s": None,
            "history_p90_s": None,
            "from_estimate_table": False,
        }

    sug: dict[str, Any] | None = None
    if table_doc is not None:
        # Step 2: direct family_hint or row_id match
        sug = akpl_p0.suggest_estimate_from_table(
            table_doc,
            row_id,
            units=units,
            unit_key=None,
            family=family_hint,
        )
        # Step 3: stage-class reference families in akpl_p0_estimate_table.json
        if sug is None:
            for ref_fam in STAGE_ESTIMATE_REF_FAMILIES[(stage, surface.backend)]:
                sug = akpl_p0.suggest_estimate_from_table(
                    table_doc,
                    row_id,
                    units=units,
                    unit_key=None,
                    family=ref_fam,
                )
                if sug is not None:
                    break
        # Step 4: unit_key match
        if sug is None:
            sug = akpl_p0.suggest_estimate_from_table(
                table_doc,
                row_id,
                units=units,
                unit_key=unit_key,
                family=None,
            )

    if sug is not None:
        raw_est = int(sug["estimate_s"])
        est = max(MIN_ESTIMATE_S, raw_est)
        ov_thr = akpl_p0.overrun_threshold_s(est, factor=overrun_factor)
        assert ov_thr is not None
        just = str(sug["estimate_justification"])
        if est > raw_est:
            just += f"; raised to {MIN_ESTIMATE_S} s row minimum (overrun>{ov_thr}s)"
        return {
            "estimate_s": est,
            "overrun_threshold_s": int(ov_thr),
            "overrun_factor": overrun_factor,
            "estimate_source": f"estimate_table:{sug['source_kind']}:{sug['source_name']}",
            "estimate_justification": just,
            "unit_key": unit_key,
            "history_n": int(sug["n"]),
            "history_p50_s": sug.get("p50_s"),
            "history_p75_s": sug.get("p75_s"),
            "history_p90_s": sug.get("p90_s"),
            "from_estimate_table": True,
        }

    # Step 5: stage fallback
    est = max(MIN_ESTIMATE_S, STAGE_FALLBACK_S[(stage, surface.backend)])
    ov_thr = akpl_p0.overrun_threshold_s(est, factor=overrun_factor)
    assert ov_thr is not None
    return {
        "estimate_s": est,
        "overrun_threshold_s": int(ov_thr),
        "overrun_factor": overrun_factor,
        "estimate_source": f"stage_fallback:{stage}:{surface.backend}",
        "estimate_justification": f"stage fallback for {stage}/{surface.backend}: {est} s (overrun>{ov_thr}s)",
        "unit_key": unit_key,
        "history_n": 0,
        "history_p50_s": None,
        "history_p75_s": None,
        "history_p90_s": None,
        "from_estimate_table": False,
    }


# ---------------------------------------------------------------------------
# Part 3: DAG Verification (Acyclicity & Zero Dangling Dependencies)
# ---------------------------------------------------------------------------


def verify_chain_dag(
    specs: Iterable[Mapping[str, Any]],
    *,
    extra_known_row_ids: Iterable[str] = (),
    extra_known_box_ids: Iterable[str] = (),
    strict: bool = True,
) -> dict[str, Any]:
    """Verify row-chain DAG has zero dangling ``gate:`` / ``depends_on`` edges and zero cycles."""
    spec_list = list(specs)
    row_ids: list[str] = []
    box_ids: set[str] = set(extra_known_box_ids)
    box_to_row: dict[str, str] = {}
    spec_by_id: dict[str, Mapping[str, Any]] = {}

    for s in spec_list:
        rid = str(s.get("id") or "").strip()
        if not rid:
            raise DagValidationError("row spec missing id")
        if rid in spec_by_id:
            raise DagValidationError(f"duplicate row id in chain DAG: {rid!r}")
        spec_by_id[rid] = s
        row_ids.append(rid)
        bid = str(s.get("box_id") or "").strip()
        if bid:
            box_ids.add(bid)
            box_to_row[bid] = rid

    known_rows = set(row_ids) | set(extra_known_row_ids)
    dangling: list[str] = []
    edges: list[dict[str, str]] = []
    adj: dict[str, list[str]] = {rid: [] for rid in row_ids}
    indeg: dict[str, int] = {rid: 0 for rid in row_ids}

    for s in spec_list:
        rid = str(s["id"])
        deps = s.get("depends_on") or []
        gates = s.get("gate") or []

        for dep in deps:
            dep_s = str(dep).strip()
            if not dep_s or dep_s not in known_rows:
                dangling.append(f"{rid}:depends_on:{dep_s!r}")
                continue
            if dep_s == rid:
                dangling.append(f"{rid}:self_depends_on:{dep_s!r}")
                continue
            if dep_s in adj:
                adj[dep_s].append(rid)
                indeg[rid] += 1
            edges.append({"from": dep_s, "to": rid, "kind": "depends_on"})

        for g in gates:
            g_s = str(g).strip()
            if not g_s.startswith("gate:") or len(g_s) <= 5:
                dangling.append(f"{rid}:malformed_gate:{g_s!r}")
                continue
            target_box = g_s[5:].strip()
            if target_box not in box_ids:
                dangling.append(f"{rid}:gate:{target_box}")
                continue
            src_row = box_to_row.get(target_box)
            if src_row == rid:
                dangling.append(f"{rid}:self_gate:{target_box}")
                continue
            if src_row is not None and not any(e["from"] == src_row and e["to"] == rid for e in edges):
                adj[src_row].append(rid)
                indeg[rid] += 1
            edges.append({"from": src_row or target_box, "to": rid, "gate": g_s, "kind": "gate"})

    # Kahn's topological sort for exact acyclicity proof
    q: deque[str] = deque(rid for rid in row_ids if indeg[rid] == 0)
    topo: list[str] = []
    while q:
        cur = q.popleft()
        topo.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    cycle_nodes = [rid for rid in row_ids if rid not in topo]
    is_acyclic = len(cycle_nodes) == 0 and not any(":self_" in d for d in dangling)

    result = {
        "is_acyclic": is_acyclic,
        "node_count": len(row_ids),
        "edge_count": len(edges),
        "topological_order": topo,
        "cycle_nodes": cycle_nodes,
        "dangling_deps": dangling,
        "edges": edges,
    }
    if strict:
        if dangling:
            raise DanglingDependencyError(f"DAG contains dangling/invalid dependencies: {dangling}")
        if not is_acyclic:
            raise DagValidationError(f"DAG contains a cycle involving nodes: {cycle_nodes}")
    return result


# ---------------------------------------------------------------------------
# Part 4: 4-Stage Chain Scaffolder + Owner Publish Manifest
# ---------------------------------------------------------------------------


def make_row_id(cand: CandidateRecord, stage: str) -> str:
    return f"akc-{_slug(cand.candidate_id, max_len=36)}-{stage.replace('_', '-')}-{cand.date}"


def make_box_id(cand: CandidateRecord, stage: str) -> str:
    return f"AKC-{_slug(cand.candidate_id, max_len=32).upper()}-{stage.replace('_', '-').upper()}"


def _stage_policy_defaults(stage: str, surface: SurfaceSpec, cand: CandidateRecord) -> dict[str, Any]:
    kld_pol = akpl_p1.load_kld_policy()
    ppl_cfg = akpl_p1.default_ppl_contract()
    fut_cfg = akpl_p1.default_futility_cfg()
    bench_cfg = akpl_p1.default_bench_floors()
    backend_kld = kld_pol.get("backends", {}).get(surface.backend, [])

    if stage == "build":
        return {
            "lane": "cpu",
            "regions": BUILD_REGIONS,
            "shape": BUILD_SHAPE,
            "declared_threads": BUILD_THREADS,
            "resumable": True,
            "timing": None,
            "admission_class": None,
            "requires_quiet_host": False,
            "gate_ids": ["declared.polar", "declared.futility_harness"],
            "decision_rule": (
                "PASS if CPU+HIP experimental builds succeed, verify_ggml_linkage passes, and every "
                "V6R-4b feature test target exists and passes; FUTILITY_HARNESS_BUILD_ENV on toolchain fault; "
                "FAIL otherwise. polar PASS|FAIL."
            ),
            "stop_rule": "on-answer: build+test gate completes; on-futility: toolchain or disk fault.",
            "futility": {"rule": "stop when cmake/toolchain fault or missing base commit"},
            "keep_rule": None,
            "policy_thresholds": {
                "feature_count": len(cand.features),
                "require_one_feature_per_commit": True,
                "require_test_per_feature": True,
            },
        }
    if stage == "oracle":
        return {
            "lane": surface.lane,
            "regions": surface.oracle_regions,
            "shape": surface.shape,
            "declared_threads": surface.declared_threads,
            "resumable": True,
            "timing": None,
            "admission_class": None,
            "requires_quiet_host": surface.requires_quiet_host,
            "gate_ids": [
                "kld.27b.max",
                "dppl.27b.max",
                "top1.q38fn.min",
                "ppl.contract.floor_098",
                "ppl.contract.rel_bar",
                "declared.polar",
                "declared.futility_harness",
            ],
            "decision_rule": (
                "FAIL if 27B mean KLD > 0.003 or |dPPL| > 0.5% or Q38FN same-top1 < 93% or PPL contract "
                "agreement < 0.98; FUTILITY_HARNESS_* if residency/linkage proof fails; PASS otherwise."
            ),
            "stop_rule": "on-answer: all KLD/oracle chunks scored; on-futility: residency proof fails twice.",
            "futility": {"rule": "stop when residency proof fails twice or TBO fails or 27B mean KLD > 0.003"},
            "keep_rule": None,
            "policy_thresholds": {
                "kld_policy_schema": kld_pol.get("schema", "epyc.autokernel.graph_kld_policy.v1"),
                "max_mean_kld": 0.003,
                "max_abs_dppl_pct": 0.5,
                "min_same_top_pct": 93.0,
                "ppl_agreement_floor": float(ppl_cfg["agreement_floor"]),
                "ppl_rel_bar": float(ppl_cfg["ppl_rel_bar"]),
                "decisive_models": [str(m.get("model")) for m in backend_kld if isinstance(m, Mapping)],
            },
        }
    if stage == "timing":
        pairs = int(cand.cap_overrides.get("timing", {}).get("pairs") or cand.recipe.get("pairs") or 5)
        tg128_floor = akpl_p1.speed_floor_pct(bench_cfg["floors"], "tg128", pairs) or 2.422
        pp512_floor = akpl_p1.speed_floor_pct(bench_cfg["floors"], "pp512", pairs) or 0.479
        return {
            "lane": surface.lane,
            "regions": surface.regions,
            "shape": surface.shape,
            "declared_threads": surface.declared_threads,
            "resumable": False,
            "timing": surface.timing,
            "admission_class": surface.admission_class,
            "requires_quiet_host": surface.requires_quiet_host,
            "gate_ids": [
                "bench.speed_floor",
                "serving.speed_floor",
                "futility.stop",
                "declared.polar",
                "declared.futility_harness",
            ],
            "decision_rule": (
                f"PASS if paired A/B geomean clears bench/serving floor (tg128>{tg128_floor}%, n={pairs}); "
                "NOISE inside floor; FUTILITY_HARNESS_CONTENTION if quiet guard trips; FAIL on regression."
            ),
            "stop_rule": (
                f"on-answer: {pairs} interleaved A/B pairs complete; on-futility: interim look "
                f"(min_pairs={fut_cfg['min_pairs']}, z={fut_cfg['z_bench']}) excludes target."
            ),
            "futility": {
                "rule": (
                    f"stop when interim futility look (min_pairs={fut_cfg['min_pairs']}, "
                    f"z={fut_cfg['z_bench']}) excludes predicted gain or quiet guard trips"
                ),
            },
            "keep_rule": f"ci_lower>1.005,n={pairs},look={max(1, pairs // 2)}",
            "policy_thresholds": {
                "pairs": pairs,
                "tg128_floor_pct": tg128_floor,
                "pp512_floor_pct": pp512_floor,
                "futility_z_bench": float(fut_cfg["z_bench"]),
                "futility_z_serving": float(fut_cfg["z_serving"]),
                "futility_min_pairs": int(fut_cfg["min_pairs"]),
            },
        }
    # fold_check
    return {
        "lane": surface.lane,
        "regions": surface.regions,
        "shape": surface.shape,
        "declared_threads": surface.declared_threads,
        "resumable": True,
        "timing": "bench",
        "admission_class": surface.admission_class,
        "requires_quiet_host": surface.requires_quiet_host,
        "gate_ids": [
            "serving.speed_floor",
            "kld.27b.max",
            "dppl.27b.max",
            "top1.q38fn.min",
            "declared.polar",
            "declared.futility_harness",
        ],
        "decision_rule": (
            "PASS if composite fold geomean >= 0.995, every cell ratio >= 0.98, 27B KLD <= 0.003, "
            "Q38FN same-top1 >= 93%, and all V6R-4b feature tests pass; FAIL otherwise."
        ),
        "stop_rule": "on-answer: all composite fold steps scored; on-futility: invalid run twice.",
        "futility": {"rule": "stop when feature test target missing, linkage fails, or cell ratio < 0.98"},
        "keep_rule": "geomean>=0.995,cell_min>=0.98",
        "policy_thresholds": {
            "geomean_min": 0.995,
            "cell_min": 0.98,
            "max_mean_kld": 0.003,
            "max_abs_dppl_pct": 0.5,
            "min_same_top_pct": 93.0,
            "required_feature_tests": [
                {"feature_id": f.feature_id, "commit_sha": f.commit_sha, "test_targets": list(f.test_targets)}
                for f in cand.features
            ],
        },
    }


def _check_complete_stub(row_id: str, stage: str) -> str:
    return (
        "#!/usr/bin/env python3\n"
        f'"""Deterministic completion check for {row_id} (stage={stage})."""\n'
        "import json, pathlib, sys\n"
        "p = pathlib.Path(__file__).resolve().parent / 'out' / 'RESULT.json'\n"
        "if not p.is_file():\n"
        "    sys.exit(1)\n"
        "d = json.loads(p.read_text(encoding='utf-8'))\n"
        "sys.exit(0 if isinstance(d, dict) and d.get('complete') is True and d.get('verdict') else 1)\n"
    )


def _render_draft_box(cand: CandidateRecord, spec: Mapping[str, Any]) -> str:
    gate_str = ", ".join(spec["gate"]) if spec["gate"] else "none"
    return "\n".join([
        (
            f"- [ ] **{spec['box_id']}** [inference] AKPL-P2 {spec['stage']} for `{cand.candidate_id}` "
            f"(lineage `{cand.lineage_id}`; commit `{cand.candidate_commit[:9]}` on base "
            f"`{cand.base_champion_commit[:9]}`; surface `{cand.target_surface}`; model `{cand.model}`). "
            f"est {spec['estimate_s']} s (overrun>{spec['overrun_threshold_s']} s)."
        ),
        (
            f"      · done when: row `{spec['id']}` filed by AKPL-P1 gate_eval on "
            f"{', '.join(spec['gate_ids'])} (polar PASS/FAIL)."
        ),
        f"      · gate: {gate_str}",
        f"      · owner: {cand.owner}",
    ])


def _write_seal(row_dir: Path, file_names: Iterable[str]) -> tuple[Path, str]:
    lines: list[str] = []
    for name in sorted(file_names):
        fp = row_dir / name
        lines.append(f"{_sha256_file(fp)}  {name}")
    seal_text = "\n".join(lines) + "\n"
    seal_path = row_dir / "SOURCE.sha256"
    _atomic_write_text(seal_path, seal_text)
    return seal_path, _sha256_file(seal_path)


def scaffold_candidate_chain(
    candidate: CandidateRecord | Mapping[str, Any],
    *,
    estimate_table: Mapping[str, Any] | Path | str | None = None,
    out_dir: Path | str,
    publish_approved: bool = False,
    publish_cmd: str = DEFAULT_PUBLISH_CMD,
) -> dict[str, Any]:
    """Deterministically scaffold the 4-stage ``build -> oracle -> timing -> fold_check`` row chain.

    Writes ONLY inside ``out_dir``. **NEVER auto-publishes** (``publish_approved`` defaults to
    ``False`` and is enforced fail-closed; passing ``publish_approved=True`` here is refused so
    owner approval must occur explicitly against the materialized manifest + SHA-256 digests).
    """
    if publish_approved:
        raise PublishApprovalRequiredError(
            "REFUSED (fail-closed): scaffold_candidate_chain never auto-publishes; "
            "leave publish_approved=False and have the owner explicitly approve owner_publish_manifest.json"
        )

    cand = _coerce_candidate(candidate)
    surface = SURFACE_SPECS[cand.target_surface]
    table_doc, table_path, table_sha = _load_estimate_table(estimate_table)
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cand_dict = cand.to_dict()
    cand_path = out_root / "candidate_record.json"
    _atomic_write_text(cand_path, _canonical_json_bytes(cand_dict).decode("utf-8"))
    cand_sha = _sha256_file(cand_path)

    specs: list[dict[str, Any]] = []
    row_entries: list[dict[str, Any]] = []
    draft_boxes: list[str] = []
    prev_row_id: str | None = None
    prev_box_id: str | None = None

    for stage in STAGE_ORDER:
        prior_id = cand.prior_row_ids.get(stage)
        rid = make_row_id(cand, stage)
        if prior_id:
            m_prior = _REV_ID_RX.match(prior_id.strip())
            if prior_id.strip() == rid or (m_prior and m_prior.group("base") == rid):
                rid, _ = bump_revision_id(prior_id)
        bid = make_box_id(cand, stage)
        cap_ov = cand.cap_overrides.get(stage, {})
        rule_ov = cand.rule_overrides.get(stage, {})

        est_info = resolve_stage_estimate(stage, rid, surface, table_doc, cap_override=cap_ov)
        defaults = _stage_policy_defaults(stage, surface, cand)

        # Merge optional rule_overrides cleanly
        policy_thresholds = copy.deepcopy(defaults["policy_thresholds"])
        if "policy_thresholds" in rule_ov:
            policy_thresholds.update(copy.deepcopy(rule_ov["policy_thresholds"]))
        for k in (
            "decision_rule",
            "gate_ids",
            "futility",
            "keep_rule",
            "stop_rule",
            "admission_class",
            "timing",
            "regions",
            "resumable",
        ):
            if k in rule_ov:
                defaults[k] = copy.deepcopy(rule_ov[k])

        est_s = int(est_info["estimate_s"])
        min_win_s = int(cap_ov.get("min_window_s", min(est_s, 600)))
        default_max_win = max(min_win_s + 300, math.ceil(est_s * 1.25) + 300) if defaults["resumable"] else est_s + 600
        max_win_s = int(cap_ov.get("max_window_s", default_max_win))

        row_dir = out_root / rid
        row_dir.mkdir(parents=True, exist_ok=True)
        result_path = str(row_dir / "out" / "RESULT.json")

        prior_ev = list(cand.prior_evidence.get(stage, []))
        gate_deps = [f"gate:{prev_box_id}"] if prev_box_id else []
        depends_on = [prev_row_id] if prev_row_id else []

        spec: dict[str, Any] = {
            "schema": ROW_SPEC_SCHEMA,
            "id": rid,
            "box_id": bid,
            "revision": revision_of_id(rid),
            "stage": stage,
            "lineage": cand.lineage_id,
            "lineage_id": cand.lineage_id,
            "supersedes": prior_id,
            "supersedes_chain": [prior_id] if prior_id else [],
            "supersede_reason": "regenerated_over_prior_attempt" if prior_id else None,
            "gate": gate_deps,
            "depends_on": depends_on,
            "gate_ids": list(defaults["gate_ids"]),
            "owner": cand.owner,
            "handoff_task": f"{cand.handoff}:{bid}",
            "lane": defaults["lane"],
            "regions": defaults["regions"],
            "shape": defaults["shape"],
            "declared_threads": int(defaults["declared_threads"]),
            "resumable": bool(defaults["resumable"]),
            "timing": defaults["timing"],
            "admission_class": defaults["admission_class"],
            "requires_quiet_host": bool(defaults["requires_quiet_host"]),
            "estimate_s": est_s,
            "overrun_threshold_s": int(est_info["overrun_threshold_s"]),
            "overrun_factor": float(est_info["overrun_factor"]),
            "estimate_source": est_info["estimate_source"],
            "estimate_justification": est_info["estimate_justification"],
            "estimate_basis": {
                "schema": akpl_p0.ESTIMATE_TABLE_SCHEMA,
                "source": est_info["estimate_source"],
                "from_estimate_table": est_info["from_estimate_table"],
                "history_n": est_info["history_n"],
                "history_p50_s": est_info["history_p50_s"],
                "history_p75_s": est_info["history_p75_s"],
                "history_p90_s": est_info["history_p90_s"],
            },
            "min_window_s": min_win_s,
            "max_window_s": max_win_s,
            "unit_key": est_info["unit_key"],
            "result_path": result_path,
            "result_format": "json",
            "verdict_by": "gate_eval",
            "decision_rule": defaults["decision_rule"],
            "stop_rule": defaults["stop_rule"],
            "futility": defaults["futility"],
            "keep_rule": defaults["keep_rule"],
            "policy_thresholds": policy_thresholds,
            "baseline_ref": (
                f"base={cand.base_champion_commit[:9]} vs candidate={cand.candidate_commit[:9]} "
                f"(patch_sha256={cand.patch_sha256[:12]}, surface={cand.target_surface})"
            ),
            "target_surface": cand.target_surface,
            "target_tree": cand.target_tree,
            "target_branch": cand.target_branch,
            "kernel_store": cand.kernel_store,
            "era": cand.era,
            "model": cand.model,
            "recipe": copy.deepcopy(cand.recipe),
            "candidate": {
                "candidate_id": cand.candidate_id,
                "base_champion_commit": cand.base_champion_commit,
                "candidate_commit": cand.candidate_commit,
                "patch_sha256": cand.patch_sha256,
                "hypothesis_id": cand.hypothesis_id,
                "predicted_effect": cand.predicted_effect,
            },
            "features": [f.to_dict() for f in cand.features],
            "prior_evidence": prior_ev,
            "published": False,
            "generator": {"tool": "row_chain_scaffolder.py", "phase": "AKPL-P2", "schema": ROW_SPEC_SCHEMA},
            "notes": (
                f"AKPL-P2 {stage} stage for {cand.candidate_id} (lineage {cand.lineage_id}); "
                f"gate={gate_deps or ['none']}; {est_info['estimate_justification']}"
            ),
        }

        spec_path = row_dir / "spec.json"
        _atomic_write_text(spec_path, _canonical_json_bytes(spec).decode("utf-8"))
        chk_path = row_dir / "check_complete.py"
        _atomic_write_text(chk_path, _check_complete_stub(rid, stage))
        seal_path, seal_sha = _write_seal(row_dir, ("spec.json", "check_complete.py"))
        spec_sha = _sha256_file(spec_path)

        specs.append(spec)
        draft_boxes.append(_render_draft_box(cand, spec))
        row_entries.append({
            "stage": stage,
            "row_id": rid,
            "box_id": bid,
            "revision": spec["revision"],
            "lineage_id": cand.lineage_id,
            "supersedes": prior_id,
            "gate": list(gate_deps),
            "depends_on": list(depends_on),
            "gate_ids": list(spec["gate_ids"]),
            "lane": spec["lane"],
            "regions": spec["regions"],
            "shape": spec["shape"],
            "estimate_s": est_s,
            "overrun_threshold_s": int(est_info["overrun_threshold_s"]),
            "estimate_source": est_info["estimate_source"],
            "spec_path": str(spec_path),
            "spec_sha256": spec_sha,
            "seal_path": str(seal_path),
            "seal_sha256": seal_sha,
            "publish_command": f"{publish_cmd} {spec_path}",
        })
        prev_row_id = rid
        prev_box_id = bid

    # Verify DAG acyclicity + zero dangling deps
    dag = verify_chain_dag(specs, strict=True)

    boxes_path = out_root / f"{_slug(cand.candidate_id)}.boxes.md"
    boxes_text = (
        f"# Draft AKPL-P2 boxes for {cand.candidate_id} (lineage {cand.lineage_id}; NOT in handoffs/active/)\n\n"
        + "\n".join(draft_boxes)
        + "\n"
    )
    _atomic_write_text(boxes_path, boxes_text)
    boxes_sha = _sha256_file(boxes_path)

    preview_cmds = [r["publish_command"] for r in row_entries]
    manifest_core: dict[str, Any] = {
        "schema": OWNER_PUBLISH_MANIFEST_SCHEMA,
        "generated_at": _utc_iso(),
        "publish_approved": False,
        "auto_published": False,
        "approval": None,
        "owner": cand.owner,
        "candidate_id": cand.candidate_id,
        "lineage_id": cand.lineage_id,
        "era": cand.era,
        "target_surface": cand.target_surface,
        "candidate_record_path": str(cand_path),
        "candidate_record_sha256": cand_sha,
        "draft_boxes_path": str(boxes_path),
        "draft_boxes_sha256": boxes_sha,
        "estimate_table_schema": akpl_p0.ESTIMATE_TABLE_SCHEMA if table_doc is not None else None,
        "estimate_table_path": table_path,
        "estimate_table_sha256": table_sha,
        "dag": dag,
        "rows": row_entries,
        "single_command_publish_preview": " && ".join(preview_cmds),
        "owner_approval_instructions": (
            "Review spec digests and DAG above; approve with record_owner_approval(manifest_path, "
            "owner_id=..., approval_note=...) before executing publish commands."
        ),
    }
    manifest_core["manifest_sha256"] = _sha256_bytes(_canonical_json_bytes(manifest_core))

    manifest_path = out_root / "owner_publish_manifest.json"
    _atomic_write_text(manifest_path, _canonical_json_bytes(manifest_core).decode("utf-8"))

    return {
        "schema": OWNER_PUBLISH_MANIFEST_SCHEMA,
        "out_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "manifest": manifest_core,
        "specs": specs,
    }


def verify_publish_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Verify every spec SHA-256 digest and DAG invariant in ``owner_publish_manifest.json``."""
    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema") != OWNER_PUBLISH_MANIFEST_SCHEMA:
        raise ValueError(f"unexpected manifest schema: {manifest.get('schema')!r}")

    digest_mismatches: list[str] = []
    loaded_specs: list[dict[str, Any]] = []
    for row in manifest.get("rows", []):
        sp = Path(row["spec_path"])
        if not sp.is_file():
            digest_mismatches.append(f"missing:{row['row_id']}")
            continue
        actual_sha = _sha256_file(sp)
        if actual_sha != row["spec_sha256"]:
            digest_mismatches.append(f"sha_mismatch:{row['row_id']}")
        loaded_specs.append(json.loads(sp.read_text(encoding="utf-8")))

    dag = verify_chain_dag(loaded_specs, strict=False)
    ok = (not digest_mismatches) and dag["is_acyclic"] and (not dag["dangling_deps"])
    return {
        "ok": ok,
        "manifest_path": str(mpath),
        "publish_approved": bool(manifest.get("publish_approved")),
        "digest_mismatches": digest_mismatches,
        "dag": dag,
    }


def record_owner_approval(
    manifest_path: Path | str,
    *,
    owner_id: str,
    approval_note: str = "owner approved publish manifest",
) -> dict[str, Any]:
    """Explicitly record owner publish approval after verifying spec digests and DAG acyclicity."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise PublishApprovalRequiredError("owner_id must be a non-empty string")
    if not isinstance(approval_note, str) or not approval_note.strip():
        raise PublishApprovalRequiredError("approval_note must be a non-empty string")

    check = verify_publish_manifest(manifest_path)
    if not check["ok"]:
        raise DagValidationError(
            f"REFUSED approval: manifest integrity failed (mismatches={check['digest_mismatches']}, "
            f"dangling={check['dag']['dangling_deps']}, acyclic={check['dag']['is_acyclic']})"
        )

    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["publish_approved"] = True
    manifest["approval"] = {
        "owner_id": owner_id.strip(),
        "approval_note": approval_note.strip(),
        "approved_at": _utc_iso(),
        "verified_row_count": len(manifest["rows"]),
    }
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = _sha256_bytes(_canonical_json_bytes(manifest))
    _atomic_write_text(mpath, _canonical_json_bytes(manifest).decode("utf-8"))
    return manifest


def execute_publish_manifest(
    manifest_path: Path | str,
    *,
    publish_approved: bool = False,
    owner_id: str | None = None,
    publisher: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Execute publish commands in verified topological order ONLY with explicit owner approval.

    Fails closed unless BOTH ``publish_approved=True`` AND ``manifest["publish_approved"] is True``
    AND ``owner_id`` matches the recorded approver AND all digests/DAG checks pass.
    """
    if publish_approved is not True:
        raise PublishApprovalRequiredError("REFUSED: publish_approved=True is required to execute publish")
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise PublishApprovalRequiredError("REFUSED: owner_id is required to execute publish")

    check = verify_publish_manifest(manifest_path)
    if not check["ok"]:
        raise DagValidationError(
            f"REFUSED: manifest verification failed before publish (mismatches={check['digest_mismatches']})"
        )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("publish_approved") is not True:
        raise PublishApprovalRequiredError(
            "REFUSED: owner_publish_manifest.json has publish_approved=False; run record_owner_approval() first"
        )
    recorded_owner = ((manifest.get("approval") or {}).get("owner_id") or "").strip()
    if recorded_owner != owner_id.strip():
        raise PublishApprovalRequiredError(
            f"REFUSED: owner_id {owner_id!r} does not match recorded approver {recorded_owner!r}"
        )

    rows_by_id = {r["row_id"]: r for r in manifest["rows"]}
    ordered = [rows_by_id[rid] for rid in check["dag"]["topological_order"]]
    results = []
    for row in ordered:
        out = publisher(row) if publisher is not None else {"dry_run_command": row["publish_command"]}
        results.append({"row_id": row["row_id"], "stage": row["stage"], "result": out})
    return {
        "executed": publisher is not None,
        "publish_approved": True,
        "owner_id": owner_id.strip(),
        "topological_order": check["dag"]["topological_order"],
        "results": results,
    }


# ---------------------------------------------------------------------------
# Part 5: Deterministic Successor Emitter on Cap / Rule Change
# ---------------------------------------------------------------------------


def _load_spec_input(prior_row_spec: Mapping[str, Any] | Path | str) -> tuple[dict[str, Any], Path | None]:
    if isinstance(prior_row_spec, Mapping):
        return copy.deepcopy(dict(prior_row_spec)), None
    p = Path(prior_row_spec)
    if p.is_dir():
        p = p / "spec.json"
    if not p.is_file():
        raise FileNotFoundError(f"prior row spec not found: {p}")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"prior row spec must be a JSON object: {p}")
    return loaded, p.resolve()


def emit_successor_row(
    prior_row_spec: Mapping[str, Any] | Path | str,
    reason: str,
    *,
    new_cap_s: int | float | None = None,
    new_max_window_s: int | None = None,
    rule_change: Mapping[str, Any] | None = None,
    change_kind: str | None = None,
    prior_evidence: Iterable[str] | None = None,
    known_row_ids: Iterable[str] | None = None,
    known_box_ids: Iterable[str] | None = None,
    chain_manifest: Mapping[str, Any] | Path | str | None = None,
    out_dir: Path | str | None = None,
    overrun_factor: float | None = None,
) -> dict[str, Any]:
    """Emit a deterministic successor row on cap or rule change.

    - Bumps attempt/revision ID monotonically (``-r2``, ``-r3``, ...).
    - Binds ``supersedes: prior_row_id`` and appends to ``supersedes_chain``.
    - Preserves ``lineage_id``, ``stage``, ``gate:`` deps, and ``depends_on``.
    - Stamps ``supersede_reason``, ``change_kind``, and exact ``rule_diff``.
    - Recomputes ``overrun_threshold_s`` from ``estimate_s * overrun_factor``.
    - Validates zero dangling dependencies and acyclicity (fail-closed).
    """
    reason_s = str(reason or "").strip()
    if not reason_s:
        raise ValueError("reason must be a non-empty string")
    if new_cap_s is None and new_max_window_s is None and not rule_change:
        raise ValueError("emit_successor_row requires at least one of new_cap_s, new_max_window_s, or rule_change")

    prior, prior_path = _load_spec_input(prior_row_spec)
    prior_id = str(prior.get("id") or "").strip()
    if not prior_id:
        raise ValueError("prior_row_spec missing id")
    lineage_id = str(prior.get("lineage_id") or prior.get("lineage") or "").strip()
    if not lineage_id:
        raise ValueError(f"prior_row_spec {prior_id!r} missing lineage_id")
    stage = str(prior.get("stage") or "").strip()

    # Validate inputs fail-closed
    if new_cap_s is not None:
        if not _is_finite_pos(new_cap_s):
            raise ValueError(f"new_cap_s must be finite positive, got {new_cap_s!r}")
        if float(new_cap_s) < MIN_ESTIMATE_S:
            raise ValueError(f"new_cap_s must be >= {MIN_ESTIMATE_S} s (publish_row minimum), got {new_cap_s!r}")
    if new_max_window_s is not None and not _is_finite_pos(new_max_window_s):
        raise ValueError(f"new_max_window_s must be finite positive, got {new_max_window_s!r}")

    if rule_change is not None:
        if not isinstance(rule_change, Mapping) or not rule_change:
            raise ValueError("rule_change must be a non-empty mapping when provided")
        bad_rule_keys = sorted(set(rule_change) - ALLOWED_RULE_CHANGE_KEYS)
        if bad_rule_keys:
            raise ValueError(
                f"disallowed keys in rule_change (cannot mutate identity/lineage/gates): {bad_rule_keys}"
            )
        _validate_policy_thresholds_if_present(rule_change.get("policy_thresholds"), "rule_change")

    has_cap = new_cap_s is not None or new_max_window_s is not None
    has_rule = bool(rule_change)
    inferred_kind = "cap_and_rule_change" if (has_cap and has_rule) else ("cap_change" if has_cap else "rule_change")
    if change_kind is not None:
        if change_kind not in ("cap_change", "rule_change", "cap_and_rule_change"):
            raise ValueError(f"invalid change_kind: {change_kind!r}")
        resolved_kind = change_kind
    else:
        resolved_kind = inferred_kind

    new_id, new_rev = bump_revision_id(prior_id)
    prev_rev = int(prior.get("revision") or revision_of_id(prior_id))
    if new_rev <= prev_rev:
        new_rev = prev_rev + 1

    new_spec = copy.deepcopy(prior)
    new_spec["id"] = new_id
    new_spec["revision"] = new_rev
    new_spec["lineage"] = lineage_id
    new_spec["lineage_id"] = lineage_id
    new_spec["supersedes"] = prior_id
    prior_chain = [str(x) for x in (prior.get("supersedes_chain") or []) if str(x).strip()]
    if prior_id not in prior_chain:
        prior_chain.append(prior_id)
    new_spec["supersedes_chain"] = prior_chain
    new_spec["supersede_reason"] = reason_s
    new_spec["change_kind"] = resolved_kind
    new_spec["published"] = False

    # Preserve gate: deps and depends_on verbatim
    new_spec["gate"] = list(prior.get("gate") or [])
    new_spec["depends_on"] = list(prior.get("depends_on") or [])

    rule_diff: dict[str, dict[str, Any]] = {}

    ov_fac = float(overrun_factor if overrun_factor is not None else prior.get("overrun_factor", DEFAULT_OVERRUN_FACTOR))
    if not _is_finite_pos(ov_fac):
        raise ValueError(f"invalid overrun_factor: {ov_fac!r}")
    new_spec["overrun_factor"] = ov_fac

    # Apply cap changes
    if new_cap_s is not None:
        old_est = prior.get("estimate_s")
        est_int = math.ceil(float(new_cap_s))
        if old_est != est_int:
            rule_diff["estimate_s"] = {"from": old_est, "to": est_int}
        new_spec["estimate_s"] = est_int
        new_spec["estimate_source"] = f"successor_cap_change:{prior_id}"
        new_spec["estimate_justification"] = (
            f"successor cap_change from {prior_id}: estimate_s={est_int} s ({reason_s})"
        )
        # Keep max_window_s >= estimate_s + 300 if not explicitly overridden
        if new_max_window_s is None:
            old_max = prior.get("max_window_s")
            min_win = int(prior.get("min_window_s") or min(est_int, 600))
            bumped_max = (
                max(min_win + 300, math.ceil(est_int * 1.25) + 300)
                if new_spec.get("resumable")
                else est_int + 600
            )
            if old_max is None or int(old_max) < bumped_max:
                rule_diff["max_window_s"] = {"from": old_max, "to": bumped_max}
                new_spec["max_window_s"] = bumped_max

    if new_max_window_s is not None:
        old_max = prior.get("max_window_s")
        mw_int = math.ceil(float(new_max_window_s))
        if old_max != mw_int:
            rule_diff["max_window_s"] = {"from": old_max, "to": mw_int}
        new_spec["max_window_s"] = mw_int

    # Recompute overrun_threshold_s deterministically
    old_ov_thr = prior.get("overrun_threshold_s")
    new_ov_thr = akpl_p0.overrun_threshold_s(new_spec["estimate_s"], factor=ov_fac)
    if new_ov_thr is None:
        raise ValueError(f"unable to compute overrun_threshold_s for estimate_s={new_spec.get('estimate_s')!r}")
    new_spec["overrun_threshold_s"] = int(new_ov_thr)
    if old_ov_thr != int(new_ov_thr):
        rule_diff["overrun_threshold_s"] = {"from": old_ov_thr, "to": int(new_ov_thr)}

    # Apply rule changes
    if rule_change:
        for k, v in rule_change.items():
            if k == "policy_thresholds" and isinstance(v, Mapping) and isinstance(new_spec.get(k), Mapping):
                merged = copy.deepcopy(dict(new_spec[k]))
                sub_diff: dict[str, dict[str, Any]] = {}
                for pk, pv in v.items():
                    if merged.get(pk) != pv:
                        sub_diff[pk] = {"from": merged.get(pk), "to": copy.deepcopy(pv)}
                    merged[pk] = copy.deepcopy(pv)
                if sub_diff:
                    rule_diff["policy_thresholds"] = sub_diff
                new_spec[k] = merged
            else:
                old_val = prior.get(k)
                if old_val != v:
                    rule_diff[k] = {"from": copy.deepcopy(old_val), "to": copy.deepcopy(v)}
                new_spec[k] = copy.deepcopy(v)

    if not rule_diff:
        raise ValueError("emit_successor_row produced an empty rule_diff (requested cap/rule matches prior spec)")

    # Cite prior evidence
    cited = list(prior.get("prior_evidence") or [])
    for ev in prior_evidence or ():
        ev_s = str(ev).strip()
        if ev_s and ev_s not in cited:
            cited.append(ev_s)
    prior_res = str(prior.get("result_path") or "").strip()
    if prior_res and os.path.exists(prior_res) and prior_res not in cited:
        cited.append(prior_res)
    new_spec["prior_evidence"] = cited
    new_spec["rule_diff"] = rule_diff

    # Rewrite self-referential result_path to the successor row dir
    target_root = Path(out_dir).resolve() if out_dir is not None else (prior_path.parent.parent if prior_path else None)
    if target_root is not None:
        new_spec["result_path"] = str(target_root / new_id / "out" / "RESULT.json")
    elif prior_res and prior_id in prior_res:
        new_spec["result_path"] = prior_res.replace(prior_id, new_id)

    new_spec["notes"] = (
        f"{prior.get('notes', '')} | successor of {prior_id} ({resolved_kind}): {reason_s}; "
        f"diff={sorted(rule_diff)}"
    ).strip(" |")

    # Validate zero dangling dependencies & acyclicity
    k_rows: set[str] = set(known_row_ids or ())
    k_boxes: set[str] = set(known_box_ids or ())
    peer_specs: list[dict[str, Any]] = []

    if chain_manifest is not None:
        if isinstance(chain_manifest, (Path, str)):
            m_doc = json.loads(Path(chain_manifest).read_text(encoding="utf-8"))
        elif isinstance(chain_manifest, Mapping):
            m_doc = dict(chain_manifest)
        else:
            raise TypeError(f"unsupported chain_manifest type: {type(chain_manifest).__name__}")
        for r in m_doc.get("rows", []):
            k_rows.add(str(r["row_id"]))
            if r.get("box_id"):
                k_boxes.add(str(r["box_id"]))
            sp = Path(r["spec_path"]) if r.get("spec_path") else None
            if sp is not None and sp.is_file() and str(r["row_id"]) != prior_id:
                peer_specs.append(json.loads(sp.read_text(encoding="utf-8")))

    # When no external manifest/set was provided, validate syntax + self-ref; when provided, validate full closure!
    if k_rows or k_boxes:
        dag = verify_chain_dag(
            [*peer_specs, new_spec],
            extra_known_row_ids=k_rows,
            extra_known_box_ids=k_boxes,
            strict=True,
        )
    else:
        # Validate structural gate syntax and non-self-referential edges
        dangling_local: list[str] = []
        for g in new_spec["gate"]:
            gs = str(g).strip()
            if not gs.startswith("gate:") or len(gs) <= 5:
                dangling_local.append(f"{new_id}:malformed_gate:{gs!r}")
            elif gs[5:].strip() == str(new_spec.get("box_id") or "").strip():
                dangling_local.append(f"{new_id}:self_gate:{gs[5:]}")
        for dep in new_spec["depends_on"]:
            ds = str(dep).strip()
            if not ds or ds == new_id:
                dangling_local.append(f"{new_id}:invalid_depends_on:{ds!r}")
        if dangling_local:
            raise DanglingDependencyError(f"successor has invalid/dangling deps: {dangling_local}")
        dag = {
            "is_acyclic": True,
            "dangling_deps": [],
            "node_count": 1,
            "edge_count": len(new_spec["gate"]) + len(new_spec["depends_on"]),
            "topological_order": [new_id],
        }

    spec_bytes = _canonical_json_bytes(new_spec)
    spec_sha = _sha256_bytes(spec_bytes)
    spec_path_out: Path | None = None
    seal_path_out: Path | None = None

    if out_dir is not None:
        succ_dir = Path(out_dir).resolve() / new_id
        succ_dir.mkdir(parents=True, exist_ok=True)
        spec_path_out = succ_dir / "spec.json"
        _atomic_write_text(spec_path_out, spec_bytes.decode("utf-8"))
        chk_path = succ_dir / "check_complete.py"
        _atomic_write_text(chk_path, _check_complete_stub(new_id, stage or "stage"))
        seal_path_out, _ = _write_seal(succ_dir, ("spec.json", "check_complete.py"))

    return {
        "schema": SUCCESSOR_EVENT_SCHEMA,
        "prior_row_id": prior_id,
        "successor_row_id": new_id,
        "revision": new_rev,
        "lineage_id": lineage_id,
        "stage": stage,
        "supersedes": prior_id,
        "supersedes_chain": list(new_spec["supersedes_chain"]),
        "supersede_reason": reason_s,
        "change_kind": resolved_kind,
        "rule_diff": rule_diff,
        "estimate_s": new_spec["estimate_s"],
        "overrun_threshold_s": new_spec["overrun_threshold_s"],
        "gate": list(new_spec["gate"]),
        "depends_on": list(new_spec["depends_on"]),
        "dangling_deps": list(dag["dangling_deps"]),
        "dag_verified": bool(dag["is_acyclic"] and not dag["dangling_deps"]),
        "spec": new_spec,
        "spec_sha256": spec_sha,
        "spec_path": str(spec_path_out) if spec_path_out is not None else None,
        "seal_path": str(seal_path_out) if seal_path_out is not None else None,
        "published": False,
    }


# ---------------------------------------------------------------------------
# Part 6: Management-Session C27 Fold-Check Candidate + AKPL-P1 Compatibility
# ---------------------------------------------------------------------------


def build_c27_r3_candidate_record(*, target_surface: str = "mi210_gpu", date: str = "20261201") -> CandidateRecord:
    """Real management-session ``C27-r3`` unified fold-check candidate grounded in ``C27-R3-UNIFIED-BUILD.json``."""
    return CandidateRecord(
        candidate_id="c27-r3-ink2-300tps",
        base_champion_commit="16ba80e29e7f9c2298c3d1125436f425940a94ea",
        candidate_commit="dc7f6eb496a2336dac1983940d9f317ddd61943a",
        patch_sha256="03fdb94b268cd454f96b8ffc873496619a1b53107458dab465726a2a15c77ba5",
        target_surface=target_surface,
        model="Inkling-2-Mini-GSQ-RCO-IQ3_S-hip100 + Qwen3.8-27B Q8_0",
        recipe={
            "serving_path": "27b-q8_0|mi210" if target_surface.startswith("mi210") else "q38fn-ud-iq4xs-cpu|cpu",
            "era": CURRENT_ERA,
            "pairs": 5,
            "target_arch": "gfx90a" if target_surface.startswith("mi210") else "zen4_avx512",
            "source_receipt": "data/c26-campaign-20261130/C27-R3-UNIFIED-BUILD.json",
            "llama_build_number": 10829,
        },
        target_tree="/mnt/raid0/llm/llama.cpp-experimental",
        target_branch="c27-r3-ink2-300tps",
        kernel_store=(
            "/mnt/raid0/llm/kernels/builds/gpu-20261201-dc7f6eb49-c27r3"
            if target_surface.startswith("mi210")
            else "/mnt/raid0/llm/kernels/builds/cpu-20261201-dc7f6eb49-c27r3"
        ),
        hypothesis_id="C27-R3-FOLD-CHECK",
        predicted_effect="+15% MI210 Inkling-2-Mini decode via DSpark + GGML_CUDA_INK2_FUSE=1 with 0 KLD regression",
        handoff="handoffs/active/churn-pipeline.md",
        owner="autokernel",
        date=date,
        features=(
            FeatureCommit(
                feature_id="INK2-PORT-2d",
                commit_sha="124c3db2ace9d9e8c9a45b8f843ded07059ccd08",
                test_targets=("test-inkling2-dspark", "test-dsv41-dspark-rollback"),
                subject="dspark: add Inkling-2-Mini Markov RNN drafter, 48-visit taps & rollback tests (INK2-PORT-2d)",
                patch_sha256="70f897cf1a1965d5b14276524ebed63485178fb011ce82c40b9abba1c0be0b39",
            ),
            FeatureCommit(
                feature_id="EVL-02-FIX1",
                commit_sha="bf80f9c989b6da5e325ebaf05a95440dd5ea0716",
                test_targets=("test-inkling2-schema", "test-backend-ops"),
                subject="ggml-hip,inkling2: Fix 1 surgical wins — topk-moe norm_eps, tiny-K F32 GEMM, q8_1 cache",
            ),
            FeatureCommit(
                feature_id="EVL-02-FIX2AB",
                commit_sha="190fa0aebe47b388c754e034bed5086a9cb92513",
                test_targets=("test-inkling2-fuse-plan", "test-backend-ops"),
                subject="ggml-hip: Fix 2A/2B Inkling-2 fused micro-kernels, SITU & cross-boundary fusions",
            ),
            FeatureCommit(
                feature_id="EVL-02-FIX3",
                commit_sha="2467e7ae04302fd16f303fe77f035d00b31d9e90",
                test_targets=("test-backend-ops",),
                subject="ggml-hip: Fix 3 CDNA2 low-quant/K-quant WPR+LDS and mmvq_mmid_max_batch_cdna=8",
            ),
            FeatureCommit(
                feature_id="C27R3-C7R-TAP-GUARD",
                commit_sha="dc7f6eb496a2336dac1983940d9f317ddd61943a",
                test_targets=("test-inkling2-fuse-plan", "test-inkling2-dspark"),
                subject="ggml-hip: fix ink2 C7R extra_write alloc_pos check & 48-visit tap-materialization test",
            ),
        ),
    )


def check_akpl_p1_compatibility(
    specs: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify every scaffolded stage spec evaluates cleanly through ``akpl_p1_gate_evaluator`` (0 LLM turns)."""
    kld_pol = akpl_p1.load_kld_policy()
    bench_cfg = akpl_p1.default_bench_floors()
    ppl_cfg = akpl_p1.default_ppl_contract()
    fut_cfg = akpl_p1.default_futility_cfg()

    stage_verdicts: dict[str, dict[str, Any]] = {}
    all_valid = True

    for spec in specs:
        stage = str(spec["stage"])
        rid = str(spec["id"])
        backend = "gpu" if spec.get("lane") == "gpu" else "cpu"
        if stage == "build":
            payload: dict[str, Any] = {
                "complete": True,
                "verdict": "PASS",
                "polar": "PASS",
                "stage": stage,
                "backend": backend,
                "at": "2026-12-01T06:53:00Z",
                "tests_passed": 17,
                "tests_total": 17,
            }
        elif stage == "oracle":
            payload = {
                "complete": True,
                "verdict": "PASS",
                "polar": "PASS",
                "stage": stage,
                "backend": backend,
                "at": "2026-12-01T06:54:00Z",
                "kld": {
                    "q38_27b": {"mean_kld": 0.0008, "dppl_pct": 0.12, "ppl_contract_agreement": 0.996},
                    "q38fn": {"same_top1_pct": 94.36},
                },
                "ppl_contract": {"agreement": 0.996, "ppl_rel": 0.0012},
            }
        elif stage == "timing":
            pairs = int((spec.get("policy_thresholds") or {}).get("pairs") or 5)
            payload = {
                "complete": True,
                "verdict": "PASS",
                "polar": "PASS",
                "stage": stage,
                "backend": backend,
                "at": "2026-12-01T06:55:00Z",
                "speed": {
                    "model": bench_cfg["floor_model"],
                    "surface": "tg128",
                    "pairs": pairs,
                    "effect_pct": 4.85,
                },
                "serving": {
                    "calibrated": True,
                    "surface": str(spec.get("target_surface") or "mi210_gpu"),
                    "effect_pct": 6.2,
                    "floor_pct": 1.5,
                },
            }
        else:  # fold_check
            thr = spec.get("policy_thresholds") or {}
            payload = {
                "complete": True,
                "verdict": "PASS",
                "polar": "PASS",
                "stage": stage,
                "backend": backend,
                "at": "2026-12-01T06:56:00Z",
                "rule": {
                    "geomean_min": float(thr.get("geomean_min", 0.995)),
                    "cell_min": float(thr.get("cell_min", 0.98)),
                },
                "decode": {
                    "geomean": 1.032,
                    "cells": {"P1_d1k": {"ratio": 1.028}, "P2_d4k": {"ratio": 1.036}},
                },
                "kld": {
                    "q38_27b": {"mean_kld": 0.0009, "dppl_pct": 0.14},
                    "q38fn": {"same_top1_pct": 94.36},
                },
            }

        verdict = akpl_p1.evaluate_result(
            payload,
            kld_policy=kld_pol,
            bench_floors=bench_cfg,
            ppl_contract=ppl_cfg,
            futility_cfg=fut_cfg,
            ended={"rc": "0", "reason": "complete"},
            row=rid,
            backend=backend,
            manifest=spec,
        )
        schema_errs = akpl_p1.validate_verdict(verdict)
        ok = (
            not schema_errs
            and verdict["verdict"] == "PASS"
            and verdict["llm_turns"] == 0
            and verdict["policy_decided"] is True
        )
        if not ok:
            all_valid = False
        stage_verdicts[stage] = {
            "row_id": rid,
            "verdict": verdict["verdict"],
            "filed_verdict": verdict["filed_verdict"],
            "gate_id": verdict["gate_id"],
            "layer": verdict["layer"],
            "policy_decided": verdict["policy_decided"],
            "llm_turns": verdict["llm_turns"],
            "checks_count": len(verdict["checks"]),
            "schema_valid": not schema_errs,
        }

    # Negative control: oracle KLD breach must fail closed with kld.27b.max
    neg_verdict = akpl_p1.evaluate_result(
        {
            "complete": True,
            "verdict": "PASS",
            "polar": "PASS",
            "stage": "oracle",
            "backend": "gpu",
            "at": "2026-12-01T06:54:00Z",
            "kld": {"q38_27b": {"mean_kld": 0.0091, "dppl_pct": 0.12}},
        },
        kld_policy=kld_pol,
        bench_floors=bench_cfg,
        ppl_contract=ppl_cfg,
        futility_cfg=fut_cfg,
        ended={"rc": "0", "reason": "complete"},
        row="akc-c27-r3-neg-oracle-20261201",
        backend="gpu",
    )
    neg_ok = neg_verdict["verdict"] == "FAIL" and neg_verdict["gate_id"] == "kld.27b.max" and neg_verdict["llm_turns"] == 0
    if not neg_ok:
        all_valid = False

    return {
        "compatible": all_valid,
        "evaluator_schema": akpl_p1.SCHEMA,
        "stage_verdicts": stage_verdicts,
        "negative_kld_breach_control": {
            "verdict": neg_verdict["verdict"],
            "gate_id": neg_verdict["gate_id"],
            "layer": neg_verdict["layer"],
            "llm_turns": neg_verdict["llm_turns"],
            "passed_control": neg_ok,
        },
    }


def run_dry_run_chain_demo(
    candidate: CandidateRecord | Mapping[str, Any] | None = None,
    *,
    estimate_table: Mapping[str, Any] | Path | str | None = None,
    out_dir: Path | str,
    owner_approver: str = "autokernel",
) -> dict[str, Any]:
    """Run an end-to-end offline dry-run driving a management-session candidate through AKPL-P2.

    Executes ZERO inference and writes ONLY inside ``out_dir``.
    """
    cand = build_c27_r3_candidate_record() if candidate is None else _coerce_candidate(candidate)
    sc = scaffold_candidate_chain(cand, estimate_table=estimate_table, out_dir=out_dir)
    manifest = sc["manifest"]
    manifest_path = Path(sc["manifest_path"])
    specs_by_stage = {s["stage"]: s for s in sc["specs"]}

    # 1. Prove fail-closed publish refusal prior to owner approval
    unapproved_refused = False
    try:
        execute_publish_manifest(manifest_path, publish_approved=True, owner_id=owner_approver)
    except PublishApprovalRequiredError:
        unapproved_refused = True

    # 2. Simulate explicit owner approval + dry-run publish callback (ZERO real publish)
    approved_manifest = record_owner_approval(
        manifest_path,
        owner_id=owner_approver,
        approval_note="dry-run owner approval preview for C27-r3 fold check",
    )
    dry_run_published: list[str] = []
    pub_exec = execute_publish_manifest(
        manifest_path,
        publish_approved=True,
        owner_id=owner_approver,
        publisher=lambda row: (dry_run_published.append(row["row_id"]), {"dry_run": True})[1],
    )

    # 3. AKPL-P1 gate evaluation compatibility across all 4 stages + negative control
    p1_compat = check_akpl_p1_compatibility(sc["specs"])

    # 4. Successor emitter: cap_change on timing stage
    timing_spec = specs_by_stage["timing"]
    cap_succ = emit_successor_row(
        timing_spec,
        "raised timing cap after quiet window re-estimation",
        new_cap_s=max(3600, int(timing_spec["estimate_s"]) + 1200),
        chain_manifest=manifest,
        out_dir=out_dir,
    )

    # 5. Successor emitter: rule_change on fold_check stage
    fold_spec = specs_by_stage["fold_check"]
    rule_succ = emit_successor_row(
        fold_spec,
        "tightened C27-r3 composite fold geomean floor to 0.998 per management ruling",
        rule_change={
            "decision_rule": (
                "PASS if composite fold geomean >= 0.998, every cell ratio >= 0.985, 27B KLD <= 0.003, "
                "Q38FN same-top1 >= 93%, and all V6R-4b feature tests pass; FAIL otherwise."
            ),
            "policy_thresholds": {"geomean_min": 0.998, "cell_min": 0.985},
            "keep_rule": "geomean>=0.998,cell_min>=0.985",
        },
        prior_evidence=["data/c26-campaign-20261130/C27-R3-UNIFIED-BUILD.json"],
        chain_manifest=manifest,
        out_dir=out_dir,
    )

    # 6. AKPL-P0 overrun classifier cross-check on each stage
    overrun_checks = {
        s["stage"]: {
            "estimate_s": s["estimate_s"],
            "exact_threshold_s": round(float(s["estimate_s"]) * float(s["overrun_factor"]), 3),
            "overrun_threshold_s": s["overrun_threshold_s"],
            "at_exact_threshold_flag": akpl_p0.classify_overrun(
                float(s["estimate_s"]) * float(s["overrun_factor"]), s["estimate_s"]
            )["overrun_flag"],
            "above_threshold_flag": akpl_p0.classify_overrun(
                s["overrun_threshold_s"] + 1, s["estimate_s"]
            )["overrun_flag"],
        }
        for s in sc["specs"]
    }

    return {
        "schema": DRY_RUN_SUMMARY_SCHEMA,
        "candidate_id": cand.candidate_id,
        "lineage_id": cand.lineage_id,
        "target_surface": cand.target_surface,
        "era": cand.era,
        "feature_count": len(cand.features),
        "feature_ids": [f.feature_id for f in cand.features],
        "initial_publish_approved": manifest["publish_approved"],
        "auto_published": manifest["auto_published"],
        "unapproved_publish_refused": unapproved_refused,
        "owner_approval_recorded": approved_manifest["publish_approved"],
        "dry_run_published_order": dry_run_published,
        "dag": {
            "is_acyclic": manifest["dag"]["is_acyclic"],
            "node_count": manifest["dag"]["node_count"],
            "edge_count": manifest["dag"]["edge_count"],
            "dangling_deps": manifest["dag"]["dangling_deps"],
            "topological_order": manifest["dag"]["topological_order"],
        },
        "stages": [
            {
                "stage": r["stage"],
                "row_id": r["row_id"],
                "box_id": r["box_id"],
                "lane": r["lane"],
                "regions": r["regions"],
                "shape": r["shape"],
                "gate": r["gate"],
                "depends_on": r["depends_on"],
                "estimate_s": r["estimate_s"],
                "overrun_threshold_s": r["overrun_threshold_s"],
                "estimate_source": r["estimate_source"],
                "spec_sha256": r["spec_sha256"],
            }
            for r in manifest["rows"]
        ],
        "successor_cap_change": {
            "prior_row_id": cap_succ["prior_row_id"],
            "successor_row_id": cap_succ["successor_row_id"],
            "revision": cap_succ["revision"],
            "lineage_id": cap_succ["lineage_id"],
            "supersedes": cap_succ["supersedes"],
            "supersede_reason": cap_succ["supersede_reason"],
            "change_kind": cap_succ["change_kind"],
            "estimate_s": cap_succ["estimate_s"],
            "overrun_threshold_s": cap_succ["overrun_threshold_s"],
            "gate": cap_succ["gate"],
            "depends_on": cap_succ["depends_on"],
            "rule_diff": cap_succ["rule_diff"],
            "dangling_deps": cap_succ["dangling_deps"],
            "dag_verified": cap_succ["dag_verified"],
            "spec_sha256": cap_succ["spec_sha256"],
        },
        "successor_rule_change": {
            "prior_row_id": rule_succ["prior_row_id"],
            "successor_row_id": rule_succ["successor_row_id"],
            "revision": rule_succ["revision"],
            "lineage_id": rule_succ["lineage_id"],
            "supersedes": rule_succ["supersedes"],
            "supersede_reason": rule_succ["supersede_reason"],
            "change_kind": rule_succ["change_kind"],
            "estimate_s": rule_succ["estimate_s"],
            "overrun_threshold_s": rule_succ["overrun_threshold_s"],
            "gate": rule_succ["gate"],
            "depends_on": rule_succ["depends_on"],
            "rule_diff": rule_succ["rule_diff"],
            "dangling_deps": rule_succ["dangling_deps"],
            "dag_verified": rule_succ["dag_verified"],
            "spec_sha256": rule_succ["spec_sha256"],
        },
        "akpl_p1_compatibility": p1_compat,
        "akpl_p0_overrun_checks": overrun_checks,
        "publish_execution_order": pub_exec["topological_order"],
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("scaffold", help="Scaffold a 4-stage row chain from a candidate record JSON")
    p_sc.add_argument("--candidate", required=True, help="Path to candidate_record JSON")
    p_sc.add_argument("--out-dir", required=True, help="Output directory for scaffolded specs and manifest")
    p_sc.add_argument("--estimate-table", default=None, help="Path to akpl_p0_estimate_table.json")

    p_su = sub.add_parser("successor", help="Emit a cap/rule-change successor row")
    p_su.add_argument("--spec", required=True, help="Path to prior row spec.json")
    p_su.add_argument("--reason", required=True, help="Supersede reason")
    p_su.add_argument("--new-cap-s", type=float, default=None, help="Updated estimate_s cap")
    p_su.add_argument("--new-max-window-s", type=int, default=None, help="Updated max_window_s")
    p_su.add_argument("--rule-change-json", default=None, help="JSON object of rule_change overrides")
    p_su.add_argument("--manifest", default=None, help="Optional owner_publish_manifest.json for DAG verification")
    p_su.add_argument("--out-dir", default=None, help="Output directory for successor row")

    p_demo = sub.add_parser("demo-c27", help="Run offline end-to-end C27-r3 fold-check dry-run")
    p_demo.add_argument("--out-dir", required=True, help="Output directory for dry-run artifacts")
    p_demo.add_argument("--surface", default="mi210_gpu", choices=sorted(SURFACE_SPECS))
    p_demo.add_argument("--estimate-table", default=None, help="Path to akpl_p0_estimate_table.json")

    p_ver = sub.add_parser("verify-manifest", help="Verify owner_publish_manifest.json digests and DAG")
    p_ver.add_argument("--manifest", required=True, help="Path to owner_publish_manifest.json")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "scaffold":
            cand_doc = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
            res = scaffold_candidate_chain(cand_doc, estimate_table=args.estimate_table, out_dir=args.out_dir)
            print(json.dumps(res["manifest"], indent=2, sort_keys=True))
            return 0
        if args.cmd == "successor":
            rc = json.loads(args.rule_change_json) if args.rule_change_json else None
            res = emit_successor_row(
                args.spec,
                args.reason,
                new_cap_s=args.new_cap_s,
                new_max_window_s=args.new_max_window_s,
                rule_change=rc,
                chain_manifest=args.manifest,
                out_dir=args.out_dir,
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0
        if args.cmd == "demo-c27":
            cand = build_c27_r3_candidate_record(target_surface=args.surface)
            summary = run_dry_run_chain_demo(cand, estimate_table=args.estimate_table, out_dir=args.out_dir)
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.cmd == "verify-manifest":
            chk = verify_publish_manifest(args.manifest)
            print(json.dumps(chk, indent=2, sort_keys=True))
            return 0 if chk["ok"] else 1
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
