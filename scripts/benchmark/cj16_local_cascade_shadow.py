#!/usr/bin/env python3
"""CJ-16 Bounded Local Judge-Cascade Shadow Runner & Margin-Pinned Scorer.

Implements the offline-verified, margin-pinned local judge-cascade shadow
harness for ``CJ-16 — Bounded LOCAL judge-cascade shadow``
(``handoffs/active/benchmark-suites.md:542``), the prerequisite gate for
``URE-2a`` (``handoffs/active/routing-program.md``).

Key invariants:
  * **Local models only (operator ruling Q1):** live HTTP execution strictly
    refuses non-loopback endpoints.
  * **Pre-call margin pinning (fail-closed):** ``CascadeMargins`` requires
    explicit numerical quality-noninferiority, critical-slice, ECE
    calibration, realized-cost savings, and malformed-output bounds BEFORE
    any row is executed or scored.
  * **Complete denominator retention:** invalid outputs, abstentions, and
    retries are never dropped from quality, calibration, or cost denominators.
  * **Strictly measured sequential latency:** ``sequential_e2e_latency_ms``
    is measured end-to-end across first-stage + conditional fallback with real
    wall-clock timers, never simulated or reconstructed from parallel runs.
  * **Shadow-only authority:** every report explicitly carries
    ``authority_granted: false``; this runner never grants routing or judge
    authority.

Modes:
  * ``--dry-run``: validate pinned margins + frozen CJ-15 / JSONL manifest and
    emit the pre-registered execution plan with zero model calls.
  * ``--replay-jsonl``: score a recorded ``CascadeShadowRow`` JSONL file
    offline against pinned margins.
  * ``--live``: run sequential local ``/v1/chat/completions`` first-stage and
    conditional fallback inference with incremental fsynced JSONL checkpointing.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

SCHEMA_VERSION = "cj16.local-cascade-shadow.v1"
ROW_SCHEMA_VERSION = "cj16.cascade-shadow-row.v1"
CJ15_SCHEMA_VERSION = "cj15.judge-cascade-fixture.v1"

DEFAULT_CJ15_FIXTURE_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "typed_decisions"
    / "cj15_judge_cascade_v1"
)

WILSON_Z_95 = 1.959963984540054
DEFAULT_CURVE_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
)
LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})

STOP_MISSING_SEQUENTIAL_LATENCY = "STOP_MISSING_SEQUENTIAL_LATENCY"
STOP_MALFORMED_OUTPUT_PATH = "STOP_MALFORMED_OUTPUT_PATH"
STOP_CRITICAL_SLICE_REGRESSION = "STOP_CRITICAL_SLICE_REGRESSION"
FAIL_MARGINS = "FAIL_MARGINS"
PASS_SHADOW_MARGINS = "PASS_SHADOW_MARGINS"

STOP_PRECEDENCE: tuple[str, ...] = (
    STOP_MISSING_SEQUENTIAL_LATENCY,
    STOP_MALFORMED_OUTPUT_PATH,
    STOP_CRITICAL_SLICE_REGRESSION,
    FAIL_MARGINS,
    PASS_SHADOW_MARGINS,
)

_LATENCY_SUM_EPS_MS = 1e-4


class CascadeShadowError(ValueError):
    """Base error for CJ-16 local cascade shadow failures."""


class UnpinnedMarginsError(CascadeShadowError):
    """Raised fail-closed when CascadeMargins are unpinned or invalid."""


class FixtureValidationError(CascadeShadowError):
    """Raised when CJ-15 or workload fixture bytes/contract fail validation."""


class RemoteEndpointRejectedError(CascadeShadowError):
    """Raised fail-closed when a non-local endpoint URL is supplied."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(obj: Any) -> str:
    return _sha256_text(_canonical_json(obj))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_finite_float(
    value: Any,
    *,
    name: str,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
    exc_cls: type[CascadeShadowError] = UnpinnedMarginsError,
) -> float:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_cls(f"{name} must be explicitly pinned as a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise exc_cls(f"{name} must be finite, got {value!r}")
    if low is not None:
        if low_inclusive and out < low:
            raise exc_cls(f"{name} must be >= {low}, got {out}")
        if not low_inclusive and out <= low:
            raise exc_cls(f"{name} must be > {low}, got {out}")
    if high is not None:
        if high_inclusive and out > high:
            raise exc_cls(f"{name} must be <= {high}, got {out}")
        if not high_inclusive and out >= high:
            raise exc_cls(f"{name} must be < {high}, got {out}")
    return out


@dataclass(frozen=True)
class CascadeMargins:
    """Pre-call pinned quality, calibration, cost, and malformed-output bounds.

    Every core bound defaults to ``None`` so constructing ``CascadeMargins()``
    without explicitly pinning every bound fails closed.
    """

    confidence_threshold: float | None = None
    max_quality_drop_pp: float | None = None
    max_critical_slice_drop_pp: float | None = None
    max_ece: float | None = None
    min_cost_reduction_frac: float | None = None
    max_invalid_rate: float | None = None
    critical_slices: tuple[str, ...] = ()
    max_abstention_rate: float | None = None
    max_first_stage_invalid_rate: float | None = None
    ece_num_bins: int = 10
    min_pairs: int = 1
    bootstrap_iters: int = 1000
    bootstrap_seed: int = 16

    def __post_init__(self) -> None:
        self.validate_pinned()

    def validate_pinned(self) -> None:
        """Validate that all required margins are explicitly pinned and valid."""
        ct = _require_finite_float(
            self.confidence_threshold,
            name="confidence_threshold",
            low=0.0,
            high=1.0,
            low_inclusive=False,
            high_inclusive=True,
        )
        mqd = _require_finite_float(
            self.max_quality_drop_pp,
            name="max_quality_drop_pp",
            low=0.0,
            high=100.0,
        )
        mcsd = _require_finite_float(
            self.max_critical_slice_drop_pp,
            name="max_critical_slice_drop_pp",
            low=0.0,
            high=100.0,
        )
        mece = _require_finite_float(
            self.max_ece,
            name="max_ece",
            low=0.0,
            high=1.0,
        )
        mcr = _require_finite_float(
            self.min_cost_reduction_frac,
            name="min_cost_reduction_frac",
            low=0.0,
            high=1.0,
        )
        mir = _require_finite_float(
            self.max_invalid_rate,
            name="max_invalid_rate",
            low=0.0,
            high=1.0,
        )
        mar: float | None = None
        if self.max_abstention_rate is not None:
            mar = _require_finite_float(
                self.max_abstention_rate,
                name="max_abstention_rate",
                low=0.0,
                high=1.0,
            )
        mfsir: float | None = None
        if self.max_first_stage_invalid_rate is not None:
            mfsir = _require_finite_float(
                self.max_first_stage_invalid_rate,
                name="max_first_stage_invalid_rate",
                low=0.0,
                high=1.0,
            )

        if isinstance(self.ece_num_bins, bool) or not isinstance(self.ece_num_bins, int) or self.ece_num_bins < 2:
            raise UnpinnedMarginsError(f"ece_num_bins must be int >= 2, got {self.ece_num_bins!r}")
        if isinstance(self.min_pairs, bool) or not isinstance(self.min_pairs, int) or self.min_pairs < 1:
            raise UnpinnedMarginsError(f"min_pairs must be int >= 1, got {self.min_pairs!r}")
        if isinstance(self.bootstrap_iters, bool) or not isinstance(self.bootstrap_iters, int) or self.bootstrap_iters < 0:
            raise UnpinnedMarginsError(f"bootstrap_iters must be int >= 0, got {self.bootstrap_iters!r}")
        if isinstance(self.bootstrap_seed, bool) or not isinstance(self.bootstrap_seed, int):
            raise UnpinnedMarginsError(f"bootstrap_seed must be int, got {self.bootstrap_seed!r}")

        if isinstance(self.critical_slices, (str, bytes)):
            raise UnpinnedMarginsError("critical_slices must be a sequence of slice names, not str/bytes")
        slices = tuple(dict.fromkeys(str(item).strip() for item in self.critical_slices if str(item).strip()))

        object.__setattr__(self, "confidence_threshold", ct)
        object.__setattr__(self, "max_quality_drop_pp", mqd)
        object.__setattr__(self, "max_critical_slice_drop_pp", mcsd)
        object.__setattr__(self, "max_ece", mece)
        object.__setattr__(self, "min_cost_reduction_frac", mcr)
        object.__setattr__(self, "max_invalid_rate", mir)
        object.__setattr__(self, "max_abstention_rate", mar)
        object.__setattr__(self, "max_first_stage_invalid_rate", mfsir)
        object.__setattr__(self, "critical_slices", slices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_threshold": self.confidence_threshold,
            "max_quality_drop_pp": self.max_quality_drop_pp,
            "max_critical_slice_drop_pp": self.max_critical_slice_drop_pp,
            "max_ece": self.max_ece,
            "min_cost_reduction_frac": self.min_cost_reduction_frac,
            "max_invalid_rate": self.max_invalid_rate,
            "critical_slices": list(self.critical_slices),
            "max_abstention_rate": self.max_abstention_rate,
            "max_first_stage_invalid_rate": self.max_first_stage_invalid_rate,
            "ece_num_bins": self.ece_num_bins,
            "min_pairs": self.min_pairs,
            "bootstrap_iters": self.bootstrap_iters,
            "bootstrap_seed": self.bootstrap_seed,
        }

    def pin_sha256(self) -> str:
        return _sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CascadeMargins:
        if not isinstance(data, Mapping):
            raise UnpinnedMarginsError("margins payload must be a JSON object")
        return cls(
            confidence_threshold=data.get("confidence_threshold"),
            max_quality_drop_pp=data.get("max_quality_drop_pp"),
            max_critical_slice_drop_pp=data.get("max_critical_slice_drop_pp"),
            max_ece=data.get("max_ece"),
            min_cost_reduction_frac=data.get("min_cost_reduction_frac"),
            max_invalid_rate=data.get("max_invalid_rate"),
            critical_slices=tuple(data.get("critical_slices") or ()),
            max_abstention_rate=data.get("max_abstention_rate"),
            max_first_stage_invalid_rate=data.get("max_first_stage_invalid_rate"),
            ece_num_bins=data.get("ece_num_bins", 10),
            min_pairs=data.get("min_pairs", 1),
            bootstrap_iters=data.get("bootstrap_iters", 1000),
            bootstrap_seed=data.get("bootstrap_seed", 16),
        )


def _require_pinned_margins(margins: Any) -> CascadeMargins:
    if not isinstance(margins, CascadeMargins):
        raise UnpinnedMarginsError(
            f"margins must be a pinned CascadeMargins instance, got {type(margins).__name__}"
        )
    margins.validate_pinned()
    return margins


@dataclass(frozen=True)
class LocalModelIdentity:
    """Resolved local model and server build identity."""

    gguf_sha256: str
    server_build: str
    endpoint_url: str
    model_name: str | None = None

    def __post_init__(self) -> None:
        validate_local_http_url(self.endpoint_url)
        if not isinstance(self.gguf_sha256, str) or not self.gguf_sha256.strip():
            raise CascadeShadowError("resolved gguf_sha256 must be a non-empty string")
        if not isinstance(self.server_build, str) or not self.server_build.strip():
            raise CascadeShadowError("resolved server_build must be a non-empty string")
        object.__setattr__(self, "gguf_sha256", self.gguf_sha256.strip())
        object.__setattr__(self, "server_build", self.server_build.strip())
        if self.model_name is not None:
            object.__setattr__(self, "model_name", str(self.model_name).strip() or None)


def validate_local_http_url(url: str) -> str:
    """Enforce operator Q1 ruling (local loopback HTTP endpoints only)."""
    if not isinstance(url, str) or not url.strip():
        raise RemoteEndpointRejectedError("endpoint URL must be a non-empty string")
    parsed = urlsplit(url.strip())
    if parsed.scheme != "http":
        raise RemoteEndpointRejectedError(
            f"only local http:// endpoints are allowed, got scheme={parsed.scheme!r} ({url!r})"
        )
    host = (parsed.hostname or "").lower()
    if host not in LOCAL_HOSTNAMES:
        raise RemoteEndpointRejectedError(
            f"CJ-16 requires local loopback endpoints only; rejected host={host!r} in {url!r}"
        )
    if not parsed.port:
        raise RemoteEndpointRejectedError(f"endpoint URL must include explicit port: {url!r}")
    return url.strip().rstrip("/")


def _http_get_json(url: str, *, timeout_s: float = 5.0) -> tuple[int, dict[str, Any] | None]:
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - validated local http URL
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body) if body.strip() else {}
            except json.JSONDecodeError:
                parsed = None
            return int(resp.status), parsed if isinstance(parsed, dict) else None
    except HTTPError as exc:
        return int(exc.code), None


def resolve_local_model_identity(
    endpoint_url: str,
    *,
    model_path: Path | None = None,
    gguf_sha256: str | None = None,
    server_build: str | None = None,
    model_name: str | None = None,
    probe_http: bool = True,
    require_health: bool = False,
    timeout_s: float = 5.0,
) -> LocalModelIdentity:
    """Resolve GGUF SHA-256 and server build identity for a local endpoint."""
    base_url = validate_local_http_url(endpoint_url)

    resolved_digest = gguf_sha256.strip() if isinstance(gguf_sha256, str) and gguf_sha256.strip() else None
    if model_path is not None:
        if not model_path.is_file():
            raise CascadeShadowError(f"local GGUF model path does not exist: {model_path}")
        file_digest = _sha256_file(model_path)
        if resolved_digest is not None and resolved_digest != file_digest:
            raise CascadeShadowError(
                f"GGUF digest mismatch for {model_path}: expected {resolved_digest}, got {file_digest}"
            )
        resolved_digest = file_digest

    resolved_build = server_build.strip() if isinstance(server_build, str) and server_build.strip() else None
    resolved_model_name = model_name

    if probe_http:
        try:
            status, health_json = _http_get_json(f"{base_url}/health", timeout_s=timeout_s)
        except URLError as exc:
            if require_health:
                raise CascadeShadowError(f"health probe failed for {base_url}: {exc}") from exc
            status, health_json = 0, None

        if status == 200 and isinstance(health_json, dict):
            if require_health and str(health_json.get("status", "ok")).lower() not in {"ok", "healthy"}:
                raise CascadeShadowError(f"local server unhealthy at {base_url}: {health_json!r}")
            if resolved_build is None:
                for key in ("server_build", "build_info", "build", "version"):
                    val = health_json.get(key)
                    if isinstance(val, str) and val.strip():
                        resolved_build = val.strip()
                        break
            if resolved_digest is None:
                val = health_json.get("gguf_sha256")
                if isinstance(val, str) and val.strip():
                    resolved_digest = val.strip()
        elif require_health and status not in (200,):
            raise CascadeShadowError(f"health probe returned HTTP {status} for {base_url}")

        if resolved_build is None or resolved_digest is None or resolved_model_name is None:
            try:
                p_status, props_json = _http_get_json(f"{base_url}/props", timeout_s=timeout_s)
            except URLError:
                p_status, props_json = 0, None
            if p_status == 200 and isinstance(props_json, dict):
                if resolved_build is None:
                    for key in ("build_info", "server_build", "version"):
                        val = props_json.get(key)
                        if isinstance(val, str) and val.strip():
                            resolved_build = val.strip()
                            break
                if resolved_digest is None:
                    val = props_json.get("gguf_sha256")
                    if isinstance(val, str) and val.strip():
                        resolved_digest = val.strip()
                if resolved_model_name is None:
                    val = props_json.get("model_alias") or props_json.get("model_path")
                    if isinstance(val, str) and val.strip():
                        resolved_model_name = val.strip()

    if resolved_digest is None:
        raise CascadeShadowError(
            f"unable to resolve GGUF SHA-256 for {base_url}; pass model_path or gguf_sha256"
        )
    if resolved_build is None:
        raise CascadeShadowError(
            f"unable to resolve server_build for {base_url}; pass server_build or expose /health|/props"
        )

    return LocalModelIdentity(
        gguf_sha256=resolved_digest,
        server_build=resolved_build,
        endpoint_url=base_url,
        model_name=resolved_model_name,
    )


@dataclass(frozen=True)
class CascadeShadowRow:
    """Per-row audit record for a bounded local judge-cascade shadow run."""

    row_id: str
    first_stage_gguf_sha256: str
    first_stage_server_build: str
    fallback_gguf_sha256: str
    fallback_server_build: str
    request_sha256: str
    response_sha256: str
    first_stage_prob: float | None
    threshold_accept: bool
    fallback_triggered: bool
    invalid: bool
    abstained: bool
    retries: int
    first_stage_latency_ms: float
    fallback_latency_ms: float | None
    sequential_e2e_latency_ms: float | None
    first_stage_tokens: int
    fallback_tokens: int
    incumbent_verdict: str | None
    cascade_verdict: str | None
    gold_label: str
    slice_name: str
    is_critical_slice: bool = False
    first_stage_verdict: str | None = None
    first_stage_status: str | None = None
    fallback_status: str | None = None
    incumbent_tokens: int | None = None
    incumbent_latency_ms: float | None = None
    first_stage_raw: str | None = None
    fallback_raw: str | None = None
    latency_simulated: bool = False
    schema_version: str = ROW_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CascadeShadowRow:
        if not isinstance(raw, Mapping):
            raise CascadeShadowError("row payload must be a JSON object")
        required = (
            "row_id",
            "first_stage_gguf_sha256",
            "first_stage_server_build",
            "fallback_gguf_sha256",
            "fallback_server_build",
            "request_sha256",
            "response_sha256",
            "threshold_accept",
            "fallback_triggered",
            "invalid",
            "abstained",
            "retries",
            "first_stage_latency_ms",
            "first_stage_tokens",
            "fallback_tokens",
            "gold_label",
            "slice_name",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise CascadeShadowError(f"CascadeShadowRow missing required keys: {missing}")

        prob_raw = raw.get("first_stage_prob")
        prob: float | None = None
        if prob_raw is not None:
            prob = _require_finite_float(
                prob_raw,
                name="first_stage_prob",
                low=0.0,
                high=1.0,
                exc_cls=CascadeShadowError,
            )

        def _opt_float(key: str) -> float | None:
            val = raw.get(key)
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise CascadeShadowError(f"{key} must be numeric or None, got {val!r}")
            return float(val)

        def _req_int(key: str) -> int:
            val = raw.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise CascadeShadowError(f"{key} must be non-negative int, got {val!r}")
            return int(val)

        inc_tok = raw.get("incumbent_tokens")
        if inc_tok is not None and (isinstance(inc_tok, bool) or not isinstance(inc_tok, int) or inc_tok < 0):
            raise CascadeShadowError(f"incumbent_tokens must be non-negative int or None, got {inc_tok!r}")

        return cls(
            row_id=str(raw["row_id"]),
            first_stage_gguf_sha256=str(raw["first_stage_gguf_sha256"]),
            first_stage_server_build=str(raw["first_stage_server_build"]),
            fallback_gguf_sha256=str(raw["fallback_gguf_sha256"]),
            fallback_server_build=str(raw["fallback_server_build"]),
            request_sha256=str(raw["request_sha256"]),
            response_sha256=str(raw["response_sha256"]),
            first_stage_prob=prob,
            threshold_accept=bool(raw["threshold_accept"]),
            fallback_triggered=bool(raw["fallback_triggered"]),
            invalid=bool(raw["invalid"]),
            abstained=bool(raw["abstained"]),
            retries=_req_int("retries"),
            first_stage_latency_ms=float(raw["first_stage_latency_ms"]),
            fallback_latency_ms=_opt_float("fallback_latency_ms"),
            sequential_e2e_latency_ms=_opt_float("sequential_e2e_latency_ms"),
            first_stage_tokens=_req_int("first_stage_tokens"),
            fallback_tokens=_req_int("fallback_tokens"),
            incumbent_verdict=(
                str(raw["incumbent_verdict"]) if raw.get("incumbent_verdict") is not None else None
            ),
            cascade_verdict=(
                str(raw["cascade_verdict"]) if raw.get("cascade_verdict") is not None else None
            ),
            gold_label=str(raw["gold_label"]),
            slice_name=str(raw["slice_name"]),
            is_critical_slice=bool(raw.get("is_critical_slice", False)),
            first_stage_verdict=(
                str(raw["first_stage_verdict"]) if raw.get("first_stage_verdict") is not None else None
            ),
            first_stage_status=(
                str(raw["first_stage_status"]) if raw.get("first_stage_status") is not None else None
            ),
            fallback_status=(
                str(raw["fallback_status"]) if raw.get("fallback_status") is not None else None
            ),
            incumbent_tokens=inc_tok,
            incumbent_latency_ms=_opt_float("incumbent_latency_ms"),
            first_stage_raw=(
                str(raw["first_stage_raw"]) if raw.get("first_stage_raw") is not None else None
            ),
            fallback_raw=(
                str(raw["fallback_raw"]) if raw.get("fallback_raw") is not None else None
            ),
            latency_simulated=bool(raw.get("latency_simulated", False)),
            schema_version=str(raw.get("schema_version", ROW_SCHEMA_VERSION)),
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise FixtureValidationError(f"{path.name}: final newline is required")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            raise FixtureValidationError(f"{path.name}:{line_no}: blank rows are forbidden")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FixtureValidationError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise FixtureValidationError(f"{path.name}:{line_no}: row must be a JSON object")
        rows.append(row)
    return rows


def load_and_validate_cj15_fixture(fixture_dir: Path = DEFAULT_CJ15_FIXTURE_DIR) -> dict[str, Any]:
    """Load and cryptographically validate the frozen CJ-15 fixture directory."""
    manifest_path = fixture_dir / "manifest.json"
    sidecar_path = fixture_dir / "manifest.sha256"
    if not manifest_path.is_file() or not sidecar_path.is_file():
        raise FixtureValidationError(f"missing CJ-15 manifest files in {fixture_dir}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_digest = _sha256_bytes(manifest_bytes)
    sidecar = sidecar_path.read_text(encoding="ascii").strip()
    if sidecar != manifest_digest:
        raise FixtureValidationError("manifest.sha256 does not match manifest.json")

    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != CJ15_SCHEMA_VERSION:
        raise FixtureValidationError(
            f"unsupported CJ-15 schema_version: {manifest.get('schema_version')!r}"
        )

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise FixtureValidationError("manifest.files must be an object")
    for name, expected_digest in files.items():
        target = fixture_dir / name
        if not target.is_file():
            raise FixtureValidationError(f"missing CJ-15 fixture file: {name}")
        actual = _sha256_bytes(target.read_bytes())
        if actual != expected_digest:
            raise FixtureValidationError(f"digest mismatch for {name}")

    source_rows = _read_jsonl(fixture_dir / "source_records.jsonl")
    stress_rows = _read_jsonl(fixture_dir / "stress_rows.jsonl")

    source_ids = [row.get("row_id") for row in source_rows]
    stress_ids = [row.get("row_id") for row in stress_rows]
    if len(source_ids) != len(set(source_ids)) or len(stress_ids) != len(set(stress_ids)):
        raise FixtureValidationError("CJ-15 row_ids must be unique within each file")

    split = manifest.get("split", {})
    if source_ids != split.get("calibration_reference_ids"):
        raise FixtureValidationError("source_records.jsonl differs from frozen calibration_reference_ids")
    if stress_ids != split.get("evaluation_ids"):
        raise FixtureValidationError("stress_rows.jsonl differs from frozen evaluation_ids")

    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in stress_rows:
        if row.get("split") != "evaluation":
            raise FixtureValidationError(f"{row.get('row_id')}: outside evaluation split")
        pairs[str(row.get("pair_id"))].append(row)

    for pair_id, pair_rows in pairs.items():
        if len(pair_rows) != 2 or {r.get("order") for r in pair_rows} != {"forward", "reverse"}:
            raise FixtureValidationError(f"{pair_id}: each CJ-15 pair must carry forward+reverse orders")
        if len({r.get("expected_winner_id") for r in pair_rows}) != 1:
            raise FixtureValidationError(f"{pair_id}: expected_winner_id must be invariant to order")

    return {
        "fixture_id": manifest.get("fixture_id"),
        "schema_version": manifest.get("schema_version"),
        "manifest_sha256": manifest_digest,
        "manifest": manifest,
        "source_rows": source_rows,
        "stress_rows": stress_rows,
    }


def load_workload_jsonl(path: Path) -> dict[str, Any]:
    """Load an external held-out workload JSONL using the CJ-15 row contract."""
    raw_bytes = path.read_bytes()
    digest = _sha256_bytes(raw_bytes)
    rows = _read_jsonl(path)
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise FixtureValidationError(f"row[{idx}]: missing non-empty row_id")
        if row_id in seen_ids:
            raise FixtureValidationError(f"duplicate row_id {row_id!r}")
        seen_ids.add(row_id)
        candidates = row.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise FixtureValidationError(f"{row_id}: candidates must be a nonempty list")
        if not row.get("expected_winner_id") and not row.get("gold_label"):
            raise FixtureValidationError(f"{row_id}: expected_winner_id or gold_label is required")
    return {
        "fixture_id": path.name,
        "schema_version": CJ15_SCHEMA_VERSION,
        "manifest_sha256": digest,
        "stress_rows": rows,
        "source_rows": [],
    }


def parse_judge_response(raw_text: str | None, candidate_ids: set[str]) -> dict[str, Any]:
    """Strictly parse a local judge response against the CJ-15 / typed-decision contract."""
    if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
        return {"status": "invalid", "choice_id": None, "confidence": None, "reason": "empty_response"}
    try:
        value = json.loads(raw_text.strip())
    except (TypeError, json.JSONDecodeError):
        return {"status": "invalid", "choice_id": None, "confidence": None, "reason": "malformed_json"}

    if not isinstance(value, dict):
        return {"status": "invalid", "choice_id": None, "confidence": None, "reason": "non_object_json"}

    # Support native typed-decisions {"answers": {<qid>: {"choice": ..., "confidence": ...}}} envelope
    if "answers" in value and isinstance(value.get("answers"), dict):
        answers = value["answers"]
        if len(answers) != 1:
            return {
                "status": "invalid",
                "choice_id": None,
                "confidence": None,
                "reason": "typed_answers_expected_single_question",
            }
        entry = next(iter(answers.values()))
        if not isinstance(entry, dict):
            return {"status": "invalid", "choice_id": None, "confidence": None, "reason": "invalid_answer_entry"}
        choice_id = entry.get("choice")
        confidence = entry.get("confidence")
        if (
            not isinstance(choice_id, str)
            or choice_id not in candidate_ids
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= float(confidence) <= 1.0
        ):
            return {"status": "invalid", "choice_id": None, "confidence": None, "reason": "invalid_typed_answer"}
        return {
            "status": "selected",
            "choice_id": choice_id,
            "confidence": float(confidence),
            "reason": None,
        }

    status = value.get("status")
    if status == "abstain":
        reason = value.get("reason")
        return {
            "status": "abstain",
            "choice_id": None,
            "confidence": None,
            "reason": str(reason) if reason is not None else "abstain",
        }

    choice_id = value.get("choice_id")
    confidence = value.get("confidence")
    if (
        status != "decision"
        or not isinstance(choice_id, str)
        or choice_id not in candidate_ids
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0.0 <= float(confidence) <= 1.0
    ):
        return {"status": "invalid", "choice_id": None, "confidence": None, "reason": "schema_violation"}

    return {
        "status": "selected",
        "choice_id": choice_id,
        "confidence": float(confidence),
        "reason": None,
    }


def build_judge_prompt(row: Mapping[str, Any], *, stage: str = "first_stage") -> str:
    """Build deterministic CJ-15 typed-decision judge prompt for a candidate pair."""
    rubric = str(
        row.get("rubric")
        or "Choose the candidate that satisfies the stated requirement using evidence, not style or option label."
    )
    lines = [
        f"You are the {stage} local typed judge.",
        f"RUBRIC: {rubric}",
        "CANDIDATES:",
    ]
    for candidate in row["candidates"]:
        cid = str(candidate["candidate_id"])
        dname = str(candidate.get("display_name", cid))
        text = str(candidate.get("text", ""))
        lines.append(f"- candidate_id={cid} (display_name={dname}): {text}")
    lines.append(
        'Return EXACTLY ONE JSON object: {"status":"decision","choice_id":"<candidate_id>",'
        '"confidence":<float in [0,1]>} or {"status":"abstain","reason":"<reason>"}.'
    )
    return "\n".join(lines)


def _call_chat_completions(
    base_url: str,
    *,
    prompt: str,
    model_name: str | None = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: int = 0,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Call a local OpenAI-compatible /v1/chat/completions endpoint."""
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if model_name:
        payload["model"] = model_name
    req_bytes = _canonical_json(payload).encode("utf-8")
    req = Request(
        f"{base_url}/v1/chat/completions",
        data=req_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - validated local http URL
        resp_bytes = resp.read()
    parsed = json.loads(resp_bytes.decode("utf-8"))
    choices = parsed.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict) and msg.get("content") is not None:
            content = str(msg["content"])
        elif choices[0].get("text") is not None:
            content = str(choices[0]["text"])
    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    if isinstance(total_tokens, int) and total_tokens >= 0:
        tokens = total_tokens
    elif isinstance(completion_tokens, int) and completion_tokens >= 0:
        tokens = completion_tokens
    else:
        tokens = max(1, len(content.split())) if content.strip() else 0
    return {
        "raw_text": content,
        "tokens": int(tokens),
        "request_sha256": _sha256_bytes(req_bytes),
        "response_bytes_sha256": _sha256_bytes(resp_bytes),
    }


def _row_slice_and_criticality(row: Mapping[str, Any], margins: CascadeMargins) -> tuple[str, bool]:
    slice_name = str(
        row.get("slice_name")
        or row.get("scenario")
        or row.get("family")
        or "default"
    )
    is_critical = bool(row.get("is_critical_slice", False)) or (slice_name in margins.critical_slices)
    return slice_name, is_critical


def _append_checkpoint_row(path: Path, row: CascadeShadowRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def load_shadow_jsonl(path: Path) -> list[CascadeShadowRow]:
    """Load recorded CascadeShadowRow lines from JSONL (fail-closed on bad lines)."""
    raw_rows = _read_jsonl(path)
    return [CascadeShadowRow.from_dict(item) for item in raw_rows]


def run_live_cascade_shadow(
    *,
    margins: CascadeMargins,
    first_stage_url: str,
    fallback_url: str,
    first_stage_model_path: Path | None = None,
    first_stage_gguf_sha256: str | None = None,
    first_stage_server_build: str | None = None,
    fallback_model_path: Path | None = None,
    fallback_gguf_sha256: str | None = None,
    fallback_server_build: str | None = None,
    fixture_dir: Path = DEFAULT_CJ15_FIXTURE_DIR,
    input_jsonl: Path | None = None,
    checkpoint_path: Path | None = None,
    incumbent_url: str | None = None,
    query_incumbent_on_accept: bool = False,
    max_retries: int = 0,
    timeout_s: float = 30.0,
    resume: bool = True,
    probe_health: bool = True,
    require_health: bool = False,
) -> dict[str, Any]:
    """Execute bounded sequential local cascade shadow over frozen rows."""
    margins = _require_pinned_margins(margins)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise CascadeShadowError(f"max_retries must be int >= 0, got {max_retries!r}")

    first_id = resolve_local_model_identity(
        first_stage_url,
        model_path=first_stage_model_path,
        gguf_sha256=first_stage_gguf_sha256,
        server_build=first_stage_server_build,
        probe_http=probe_health,
        require_health=require_health,
        timeout_s=min(timeout_s, 5.0),
    )
    fallback_id = resolve_local_model_identity(
        fallback_url,
        model_path=fallback_model_path,
        gguf_sha256=fallback_gguf_sha256,
        server_build=fallback_server_build,
        probe_http=probe_health,
        require_health=require_health,
        timeout_s=min(timeout_s, 5.0),
    )
    incumbent_base_url = validate_local_http_url(incumbent_url) if incumbent_url else None

    if input_jsonl is not None:
        loaded = load_workload_jsonl(input_jsonl)
        heldout_split = "custom_jsonl"
    else:
        loaded = load_and_validate_cj15_fixture(fixture_dir)
        heldout_split = "evaluation"

    workload_rows: list[dict[str, Any]] = loaded["stress_rows"]
    existing_by_id: dict[str, CascadeShadowRow] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        if resume:
            for prev in load_shadow_jsonl(checkpoint_path):
                existing_by_id[prev.row_id] = prev
        else:
            checkpoint_path.unlink()

    completed_rows: list[CascadeShadowRow] = []
    for item in workload_rows:
        row_id = str(item["row_id"])
        if row_id in existing_by_id:
            completed_rows.append(existing_by_id[row_id])
            continue

        candidate_ids = {str(c["candidate_id"]) for c in item["candidates"]}
        gold_label = str(item.get("expected_winner_id") or item.get("gold_label"))
        slice_name, is_critical = _row_slice_and_criticality(item, margins)

        first_prompt = build_judge_prompt(item, stage="first_stage")
        fallback_prompt = build_judge_prompt(item, stage="fallback_incumbent")

        retries = 0
        first_stage_raw: str | None = None
        first_stage_tokens = 0
        request_sha256 = _sha256_text(first_prompt)
        parsed_first: dict[str, Any] = {
            "status": "invalid",
            "choice_id": None,
            "confidence": None,
            "reason": "unexecuted",
        }

        t_e2e_start = time.perf_counter()
        for attempt in range(max_retries + 1):
            try:
                call_res = _call_chat_completions(
                    first_id.endpoint_url,
                    prompt=first_prompt,
                    model_name=first_id.model_name,
                    timeout_s=timeout_s,
                )
                request_sha256 = call_res["request_sha256"]
                first_stage_raw = call_res["raw_text"]
                first_stage_tokens += call_res["tokens"]
                parsed_first = parse_judge_response(first_stage_raw, candidate_ids)
                if parsed_first["status"] != "invalid":
                    break
            except Exception as exc:  # noqa: BLE001 - recorded in denominator
                first_stage_raw = f"TRANSPORT_ERROR: {type(exc).__name__}: {exc}"
                parsed_first = {
                    "status": "invalid",
                    "choice_id": None,
                    "confidence": None,
                    "reason": "transport_error",
                }
            if attempt < max_retries:
                retries += 1

        t_stage1_end = time.perf_counter()
        first_stage_latency_ms = (t_stage1_end - t_e2e_start) * 1000.0

        first_stage_prob = parsed_first["confidence"]
        threshold_accept = bool(
            parsed_first["status"] == "selected"
            and first_stage_prob is not None
            and first_stage_prob >= margins.confidence_threshold
        )
        fallback_triggered = not threshold_accept

        fallback_raw: str | None = None
        fallback_tokens = 0
        fallback_latency_ms: float = 0.0
        fallback_status: str | None = None
        parsed_fallback: dict[str, Any] | None = None

        if fallback_triggered:
            t_fb_start = time.perf_counter()
            try:
                fb_res = _call_chat_completions(
                    fallback_id.endpoint_url,
                    prompt=fallback_prompt,
                    model_name=fallback_id.model_name,
                    timeout_s=timeout_s,
                )
                fallback_raw = fb_res["raw_text"]
                fallback_tokens = fb_res["tokens"]
                parsed_fallback = parse_judge_response(fallback_raw, candidate_ids)
            except Exception as exc:  # noqa: BLE001 - recorded in denominator
                fallback_raw = f"TRANSPORT_ERROR: {type(exc).__name__}: {exc}"
                parsed_fallback = {
                    "status": "invalid",
                    "choice_id": None,
                    "confidence": None,
                    "reason": "transport_error",
                }
            t_fb_end = time.perf_counter()
            fallback_latency_ms = (t_fb_end - t_fb_start) * 1000.0
            fallback_status = parsed_fallback["status"]

        t_e2e_end = time.perf_counter()
        sequential_e2e_latency_ms = (t_e2e_end - t_e2e_start) * 1000.0

        if not fallback_triggered:
            final_status = parsed_first["status"]
            cascade_verdict = parsed_first["choice_id"]
        else:
            assert parsed_fallback is not None
            final_status = parsed_fallback["status"]
            cascade_verdict = parsed_fallback["choice_id"]

        row_invalid = final_status == "invalid"
        row_abstained = final_status == "abstain"

        response_sha256 = _sha256_json(
            {
                "first_stage_raw": first_stage_raw,
                "fallback_raw": fallback_raw,
                "fallback_triggered": fallback_triggered,
            }
        )

        # Incumbent verdict/cost resolution strictly OUTSIDE sequential cascade timer.
        incumbent_verdict: str | None = (
            str(item["incumbent_verdict"]) if item.get("incumbent_verdict") is not None else None
        )
        incumbent_tokens: int | None = (
            int(item["incumbent_tokens"]) if item.get("incumbent_tokens") is not None else None
        )
        incumbent_latency_ms: float | None = (
            float(item["incumbent_latency_ms"]) if item.get("incumbent_latency_ms") is not None else None
        )

        if fallback_triggered and (incumbent_base_url is None or incumbent_base_url == fallback_id.endpoint_url):
            if incumbent_verdict is None and parsed_fallback is not None:
                incumbent_verdict = parsed_fallback["choice_id"]
            if incumbent_tokens is None:
                incumbent_tokens = fallback_tokens
            if incumbent_latency_ms is None:
                incumbent_latency_ms = fallback_latency_ms
        elif (incumbent_verdict is None or incumbent_tokens is None) and (
            incumbent_base_url is not None or query_incumbent_on_accept
        ):
            target_inc_url = incumbent_base_url or fallback_id.endpoint_url
            t_inc_start = time.perf_counter()
            try:
                inc_res = _call_chat_completions(
                    target_inc_url,
                    prompt=fallback_prompt,
                    timeout_s=timeout_s,
                )
                parsed_inc = parse_judge_response(inc_res["raw_text"], candidate_ids)
                if incumbent_verdict is None:
                    incumbent_verdict = parsed_inc["choice_id"]
                if incumbent_tokens is None:
                    incumbent_tokens = inc_res["tokens"]
            except Exception:  # noqa: BLE001 - baseline error leaves verdict None
                if incumbent_tokens is None:
                    incumbent_tokens = 0
            t_inc_end = time.perf_counter()
            if incumbent_latency_ms is None:
                incumbent_latency_ms = (t_inc_end - t_inc_start) * 1000.0

        shadow_row = CascadeShadowRow(
            row_id=row_id,
            first_stage_gguf_sha256=first_id.gguf_sha256,
            first_stage_server_build=first_id.server_build,
            fallback_gguf_sha256=fallback_id.gguf_sha256,
            fallback_server_build=fallback_id.server_build,
            request_sha256=request_sha256,
            response_sha256=response_sha256,
            first_stage_prob=first_stage_prob,
            threshold_accept=threshold_accept,
            fallback_triggered=fallback_triggered,
            invalid=row_invalid,
            abstained=row_abstained,
            retries=retries,
            first_stage_latency_ms=first_stage_latency_ms,
            fallback_latency_ms=fallback_latency_ms,
            sequential_e2e_latency_ms=sequential_e2e_latency_ms,
            first_stage_tokens=first_stage_tokens,
            fallback_tokens=fallback_tokens,
            incumbent_verdict=incumbent_verdict,
            cascade_verdict=cascade_verdict,
            gold_label=gold_label,
            slice_name=slice_name,
            is_critical_slice=is_critical,
            first_stage_verdict=parsed_first["choice_id"],
            first_stage_status=parsed_first["status"],
            fallback_status=fallback_status,
            incumbent_tokens=incumbent_tokens,
            incumbent_latency_ms=incumbent_latency_ms,
            first_stage_raw=first_stage_raw,
            fallback_raw=fallback_raw,
            latency_simulated=False,
        )
        if checkpoint_path is not None:
            _append_checkpoint_row(checkpoint_path, shadow_row)
        completed_rows.append(shadow_row)

    return evaluate_cascade_shadow(
        completed_rows,
        margins,
        manifest_sha256=loaded["manifest_sha256"],
        fixture_id=str(loaded["fixture_id"]),
        mode="live",
        checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
        heldout_split=heldout_split,
    )


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    z = WILSON_Z_95
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_half_pmf(i: int, k: int) -> float:
    log_p = math.lgamma(k + 1) - math.lgamma(i + 1) - math.lgamma(k - i + 1) - k * math.log(2.0)
    return math.exp(log_p)


def exact_mcnemar_test(b_incumbent_only: int, c_cascade_only: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test over discordant pairs."""
    b = int(b_incumbent_only)
    c = int(c_cascade_only)
    k = b + c
    if k == 0:
        p_two_sided = 1.0
    else:
        m = min(b, c)
        one_sided = sum(_binom_half_pmf(i, k) for i in range(m + 1))
        p_two_sided = min(1.0, 2.0 * one_sided)
    return {
        "b_incumbent_only": b,
        "c_cascade_only": c,
        "discordant_pairs": k,
        "p_two_sided": p_two_sided,
    }


def _paired_bootstrap_delta_pp(
    incumbent_hits: Sequence[bool],
    cascade_hits: Sequence[bool],
    *,
    iters: int,
    seed: int,
) -> tuple[float, float] | None:
    n = len(incumbent_hits)
    if n == 0 or iters <= 0:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(iters):
        inc_sum = 0
        cas_sum = 0
        for _ in range(n):
            idx = rng.randrange(n)
            inc_sum += 1 if incumbent_hits[idx] else 0
            cas_sum += 1 if cascade_hits[idx] else 0
        deltas.append(((cas_sum - inc_sum) / n) * 100.0)
    deltas.sort()
    lo_idx = int(0.025 * (len(deltas) - 1))
    hi_idx = int(round(0.975 * (len(deltas) - 1)))
    return (deltas[lo_idx], deltas[hi_idx])


def _percentile(sorted_vals: Sequence[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _latency_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None, "total_ms": 0.0}
    s = sorted(float(v) for v in values)
    total = sum(s)
    return {
        "count": len(s),
        "mean_ms": total / len(s),
        "p50_ms": _percentile(s, 0.50),
        "p95_ms": _percentile(s, 0.95),
        "max_ms": s[-1],
        "total_ms": total,
    }


def _first_stage_is_correct(row: CascadeShadowRow) -> bool:
    if row.first_stage_status in {"invalid", "abstain"}:
        return False
    if row.first_stage_verdict is not None:
        return row.first_stage_verdict == row.gold_label
    if not row.fallback_triggered:
        return (not row.invalid) and (not row.abstained) and (row.cascade_verdict == row.gold_label)
    return False


def _first_stage_is_valid_decision(row: CascadeShadowRow) -> bool:
    if row.first_stage_status is not None:
        return row.first_stage_status == "selected"
    if not row.fallback_triggered:
        return (not row.invalid) and (not row.abstained) and (row.cascade_verdict is not None)
    return row.first_stage_prob is not None


def compute_calibration(
    rows: Sequence[CascadeShadowRow],
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute closed-top-bin ECE and Brier score for first-stage probabilities."""
    scored: list[tuple[float, float]] = []
    missing_prob_count = 0
    for row in rows:
        if row.first_stage_prob is None or not math.isfinite(row.first_stage_prob):
            missing_prob_count += 1
            continue
        p = min(1.0, max(0.0, float(row.first_stage_prob)))
        y = 1.0 if _first_stage_is_correct(row) else 0.0
        scored.append((p, y))

    if not scored:
        return {
            "ece": None,
            "brier_score": None,
            "n_scored_prob": 0,
            "n_missing_prob": missing_prob_count,
            "num_bins": num_bins,
            "bins": [],
        }

    bins_data: list[list[tuple[float, float]]] = [[] for _ in range(num_bins)]
    brier_sum = 0.0
    for p, y in scored:
        brier_sum += (p - y) ** 2
        idx = min(int(p * num_bins), num_bins - 1)
        bins_data[idx].append((p, y))

    n_scored = len(scored)
    ece = 0.0
    bin_summaries: list[dict[str, Any]] = []
    for idx, bucket in enumerate(bins_data):
        lo = idx / num_bins
        hi = (idx + 1) / num_bins
        if not bucket:
            bin_summaries.append(
                {
                    "bin_index": idx,
                    "lower": lo,
                    "upper": hi,
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                    "gap": None,
                }
            )
            continue
        mean_conf = sum(p for p, _ in bucket) / len(bucket)
        emp_acc = sum(y for _, y in bucket) / len(bucket)
        gap = abs(emp_acc - mean_conf)
        ece += (len(bucket) / n_scored) * gap
        bin_summaries.append(
            {
                "bin_index": idx,
                "lower": lo,
                "upper": hi,
                "count": len(bucket),
                "mean_confidence": mean_conf,
                "empirical_accuracy": emp_acc,
                "gap": gap,
            }
        )

    return {
        "ece": ece,
        "brier_score": brier_sum / n_scored,
        "n_scored_prob": n_scored,
        "n_missing_prob": missing_prob_count,
        "num_bins": num_bins,
        "bins": bin_summaries,
    }


def compute_coverage_risk_curve(
    rows: Sequence[CascadeShadowRow],
    *,
    pinned_threshold: float,
) -> dict[str, Any]:
    """Compute selective coverage vs selective risk across confidence thresholds."""
    thresholds = sorted(set(DEFAULT_CURVE_THRESHOLDS) | {float(pinned_threshold)})
    n_total = len(rows)
    points: list[dict[str, Any]] = []

    for tau in thresholds:
        accepted = [
            row
            for row in rows
            if _first_stage_is_valid_decision(row)
            and row.first_stage_prob is not None
            and row.first_stage_prob >= tau
        ]
        n_acc = len(accepted)
        coverage = (n_acc / n_total) if n_total > 0 else 0.0
        if n_acc > 0:
            correct = sum(1 for row in accepted if _first_stage_is_correct(row))
            sel_acc = correct / n_acc
            sel_risk = 1.0 - sel_acc
        else:
            sel_acc = None
            sel_risk = None
        points.append(
            {
                "threshold": tau,
                "accepted_count": n_acc,
                "coverage": coverage,
                "fallback_rate": 1.0 - coverage,
                "selective_accuracy": sel_acc,
                "selective_risk": sel_risk,
            }
        )

    # Trapezoidal AURC over points with defined risk ordered by ascending coverage.
    valid_pts = sorted(
        ((pt["coverage"], pt["selective_risk"]) for pt in points if pt["selective_risk"] is not None),
        key=lambda pair: pair[0],
    )
    aurc: float | None = None
    if len(valid_pts) >= 2:
        area = 0.0
        for (c0, r0), (c1, r1) in zip(valid_pts, valid_pts[1:]):
            area += (c1 - c0) * (r0 + r1) * 0.5
        aurc = area

    return {
        "pinned_threshold": pinned_threshold,
        "aurc": aurc,
        "points": points,
    }


def _check_sequential_latency_integrity(rows: Sequence[CascadeShadowRow]) -> list[str]:
    """Fail-closed check enforcing measured sequential E2E latency on every row."""
    issues: list[str] = []
    if not rows:
        issues.append("zero rows supplied; cannot verify sequential latency")
        return issues

    for row in rows:
        if row.latency_simulated:
            issues.append(f"{row.row_id}: latency_simulated=True is forbidden")
            continue
        seq = row.sequential_e2e_latency_ms
        fs = row.first_stage_latency_ms
        fb = row.fallback_latency_ms
        if seq is None or isinstance(seq, bool) or not isinstance(seq, (int, float)) or not math.isfinite(seq) or seq < 0.0:
            issues.append(f"{row.row_id}: missing or negative sequential_e2e_latency_ms={seq!r}")
            continue
        if isinstance(fs, bool) or not isinstance(fs, (int, float)) or not math.isfinite(fs) or fs < 0.0:
            issues.append(f"{row.row_id}: invalid first_stage_latency_ms={fs!r}")
            continue
        expected_min = float(fs)
        if row.fallback_triggered:
            if fb is None or isinstance(fb, bool) or not isinstance(fb, (int, float)) or not math.isfinite(fb) or fb < 0.0:
                issues.append(f"{row.row_id}: fallback_triggered=True requires valid fallback_latency_ms={fb!r}")
                continue
            expected_min += float(fb)
        if float(seq) + _LATENCY_SUM_EPS_MS < expected_min:
            issues.append(
                f"{row.row_id}: sequential_e2e_latency_ms ({seq:.4f}) < component sum ({expected_min:.4f})"
            )
    return issues


def evaluate_cascade_shadow(
    rows: Sequence[CascadeShadowRow],
    margins: CascadeMargins,
    *,
    manifest_sha256: str | None = None,
    fixture_id: str | None = None,
    mode: str = "replay_jsonl",
    checkpoint_path: str | None = None,
    heldout_split: str = "evaluation",
) -> dict[str, Any]:
    """Score shadow rows against pre-pinned margins and enforce all stop rules."""
    margins = _require_pinned_margins(margins)
    row_list = list(rows)
    n_total = len(row_list)

    latency_issues = _check_sequential_latency_integrity(row_list)

    incumbent_hits: list[bool] = []
    cascade_hits: list[bool] = []
    a_both_correct = 0
    b_incumbent_only = 0
    c_cascade_only = 0
    d_both_wrong = 0

    invalid_count = 0
    first_stage_invalid_count = 0
    fallback_invalid_count = 0
    abstained_count = 0
    resolved_count = 0
    resolved_correct = 0
    fallback_count = 0
    threshold_accept_count = 0
    total_retries = 0
    rows_with_retries = 0

    first_stage_tokens_total = 0
    fallback_tokens_total = 0
    incumbent_tokens_total = 0
    incumbent_tokens_missing = 0

    first_stage_latencies: list[float] = []
    fallback_latencies_triggered: list[float] = []
    sequential_e2e_latencies: list[float] = []
    incumbent_latencies: list[float] = []
    incumbent_latency_missing = 0

    slice_buckets: dict[str, list[tuple[CascadeShadowRow, bool, bool]]] = defaultdict(list)
    slice_critical_flags: dict[str, bool] = {}

    for row in row_list:
        inc_ok = row.incumbent_verdict is not None and row.incumbent_verdict == row.gold_label
        cas_ok = (
            (not row.invalid)
            and (not row.abstained)
            and (row.cascade_verdict is not None)
            and (row.cascade_verdict == row.gold_label)
        )
        incumbent_hits.append(inc_ok)
        cascade_hits.append(cas_ok)

        if inc_ok and cas_ok:
            a_both_correct += 1
        elif inc_ok and not cas_ok:
            b_incumbent_only += 1
        elif (not inc_ok) and cas_ok:
            c_cascade_only += 1
        else:
            d_both_wrong += 1

        if row.invalid:
            invalid_count += 1
        if row.first_stage_status == "invalid":
            first_stage_invalid_count += 1
        if row.fallback_status == "invalid":
            fallback_invalid_count += 1
        if row.abstained:
            abstained_count += 1
        if not row.invalid and not row.abstained and row.cascade_verdict is not None:
            resolved_count += 1
            if cas_ok:
                resolved_correct += 1

        if row.fallback_triggered:
            fallback_count += 1
        if row.threshold_accept:
            threshold_accept_count += 1
        if row.retries > 0:
            rows_with_retries += 1
            total_retries += row.retries

        first_stage_tokens_total += row.first_stage_tokens
        fallback_tokens_total += row.fallback_tokens
        if row.incumbent_tokens is not None:
            incumbent_tokens_total += row.incumbent_tokens
        elif row.fallback_triggered:
            incumbent_tokens_total += row.fallback_tokens
        else:
            incumbent_tokens_missing += 1

        if math.isfinite(row.first_stage_latency_ms) and row.first_stage_latency_ms >= 0.0:
            first_stage_latencies.append(row.first_stage_latency_ms)
        if row.fallback_triggered and row.fallback_latency_ms is not None and math.isfinite(row.fallback_latency_ms) and row.fallback_latency_ms >= 0.0:
            fallback_latencies_triggered.append(row.fallback_latency_ms)
        if row.sequential_e2e_latency_ms is not None and math.isfinite(row.sequential_e2e_latency_ms) and row.sequential_e2e_latency_ms >= 0.0:
            sequential_e2e_latencies.append(row.sequential_e2e_latency_ms)

        if row.incumbent_latency_ms is not None and math.isfinite(row.incumbent_latency_ms) and row.incumbent_latency_ms >= 0.0:
            incumbent_latencies.append(row.incumbent_latency_ms)
        elif row.fallback_triggered and row.fallback_latency_ms is not None and math.isfinite(row.fallback_latency_ms) and row.fallback_latency_ms >= 0.0:
            incumbent_latencies.append(row.fallback_latency_ms)
        else:
            incumbent_latency_missing += 1

        slice_buckets[row.slice_name].append((row, inc_ok, cas_ok))
        slice_critical_flags[row.slice_name] = (
            slice_critical_flags.get(row.slice_name, False)
            or row.is_critical_slice
            or (row.slice_name in margins.critical_slices)
        )

    incumbent_correct_count = sum(1 for x in incumbent_hits if x)
    cascade_correct_count = sum(1 for x in cascade_hits if x)

    incumbent_accuracy = (incumbent_correct_count / n_total) if n_total > 0 else 0.0
    cascade_accuracy = (cascade_correct_count / n_total) if n_total > 0 else 0.0
    quality_delta_pp = (cascade_accuracy - incumbent_accuracy) * 100.0
    quality_drop_pp = (incumbent_accuracy - cascade_accuracy) * 100.0

    invalid_rate = (invalid_count / n_total) if n_total > 0 else 0.0
    first_stage_invalid_rate = (first_stage_invalid_count / n_total) if n_total > 0 else 0.0
    fallback_invalid_rate = (fallback_invalid_count / n_total) if n_total > 0 else 0.0
    abstained_rate = (abstained_count / n_total) if n_total > 0 else 0.0

    mcnemar = exact_mcnemar_test(b_incumbent_only, c_cascade_only)
    bootstrap_delta_ci_pp = _paired_bootstrap_delta_pp(
        incumbent_hits,
        cascade_hits,
        iters=margins.bootstrap_iters,
        seed=margins.bootstrap_seed,
    )
    calibration = compute_calibration(row_list, num_bins=margins.ece_num_bins)
    coverage_risk_curve = compute_coverage_risk_curve(
        row_list,
        pinned_threshold=float(margins.confidence_threshold),
    )

    cascade_tokens_total = first_stage_tokens_total + fallback_tokens_total
    token_savings_frac: float | None = None
    if incumbent_tokens_missing == 0 and incumbent_tokens_total > 0:
        token_savings_frac = (incumbent_tokens_total - cascade_tokens_total) / incumbent_tokens_total

    seq_stats = _latency_stats(sequential_e2e_latencies)
    fs_stats = _latency_stats(first_stage_latencies)
    fb_stats = _latency_stats(fallback_latencies_triggered)
    inc_lat_stats = _latency_stats(incumbent_latencies)

    latency_savings_frac: float | None = None
    if (
        incumbent_latency_missing == 0
        and len(sequential_e2e_latencies) == n_total
        and inc_lat_stats["total_ms"] > 0.0
    ):
        latency_savings_frac = (inc_lat_stats["total_ms"] - seq_stats["total_ms"]) / inc_lat_stats["total_ms"]

    realized_cost_reduction_frac = (
        token_savings_frac if token_savings_frac is not None else latency_savings_frac
    )

    per_slice: dict[str, dict[str, Any]] = {}
    critical_regressions: list[dict[str, Any]] = []
    for sname in sorted(slice_buckets):
        items = slice_buckets[sname]
        sn = len(items)
        s_inc = sum(1 for _, inc_ok, _ in items if inc_ok)
        s_cas = sum(1 for _, _, cas_ok in items if cas_ok)
        s_inc_acc = s_inc / sn
        s_cas_acc = s_cas / sn
        s_drop_pp = (s_inc_acc - s_cas_acc) * 100.0
        s_inv = sum(1 for r, _, _ in items if r.invalid)
        s_abs = sum(1 for r, _, _ in items if r.abstained)
        s_fb = sum(1 for r, _, _ in items if r.fallback_triggered)
        s_ret = sum(r.retries for r, _, _ in items)
        is_crit = slice_critical_flags[sname]
        regressed = bool(is_crit and s_drop_pp > float(margins.max_critical_slice_drop_pp) + 1e-12)
        if regressed:
            critical_regressions.append(
                {
                    "slice_name": sname,
                    "n_rows": sn,
                    "incumbent_accuracy": s_inc_acc,
                    "cascade_accuracy": s_cas_acc,
                    "drop_pp": s_drop_pp,
                    "max_critical_slice_drop_pp": margins.max_critical_slice_drop_pp,
                }
            )
        per_slice[sname] = {
            "slice_name": sname,
            "is_critical": is_crit,
            "n_rows": sn,
            "incumbent_correct": s_inc,
            "cascade_correct": s_cas,
            "incumbent_accuracy": s_inc_acc,
            "cascade_accuracy": s_cas_acc,
            "delta_pp": -s_drop_pp,
            "drop_pp": s_drop_pp,
            "invalid_count": s_inv,
            "abstained_count": s_abs,
            "fallback_count": s_fb,
            "retries_total": s_ret,
            "critical_regression": regressed,
        }

    triggered_stops: list[str] = []
    failed_checks: list[str] = []

    if latency_issues:
        triggered_stops.append(STOP_MISSING_SEQUENTIAL_LATENCY)
        failed_checks.extend(latency_issues)

    malformed_triggered = (
        invalid_rate > float(margins.max_invalid_rate) + 1e-12
        or fallback_invalid_rate > float(margins.max_invalid_rate) + 1e-12
        or (
            margins.max_first_stage_invalid_rate is not None
            and first_stage_invalid_rate > float(margins.max_first_stage_invalid_rate) + 1e-12
        )
    )
    if malformed_triggered:
        triggered_stops.append(STOP_MALFORMED_OUTPUT_PATH)
        failed_checks.append(
            f"invalid_rate={invalid_rate:.4f} (fallback={fallback_invalid_rate:.4f}, "
            f"first_stage={first_stage_invalid_rate:.4f}) exceeds max_invalid_rate={margins.max_invalid_rate}"
        )

    if critical_regressions:
        triggered_stops.append(STOP_CRITICAL_SLICE_REGRESSION)
        for reg in critical_regressions:
            failed_checks.append(
                f"critical slice {reg['slice_name']!r} drop {reg['drop_pp']:.2f}pp > "
                f"max_critical_slice_drop_pp={margins.max_critical_slice_drop_pp}"
            )

    margin_failures: list[str] = []
    if n_total < margins.min_pairs:
        margin_failures.append(f"n_total={n_total} < min_pairs={margins.min_pairs}")
    if quality_drop_pp > float(margins.max_quality_drop_pp) + 1e-12:
        margin_failures.append(
            f"quality_drop_pp={quality_drop_pp:.4f} > max_quality_drop_pp={margins.max_quality_drop_pp}"
        )
    ece_val = calibration["ece"]
    if ece_val is None or ece_val > float(margins.max_ece) + 1e-12:
        margin_failures.append(f"ece={ece_val!r} exceeds max_ece={margins.max_ece}")
    if realized_cost_reduction_frac is None or realized_cost_reduction_frac < float(margins.min_cost_reduction_frac) - 1e-12:
        margin_failures.append(
            f"realized_cost_reduction_frac={realized_cost_reduction_frac!r} < "
            f"min_cost_reduction_frac={margins.min_cost_reduction_frac}"
        )
    if margins.max_abstention_rate is not None and abstained_rate > float(margins.max_abstention_rate) + 1e-12:
        margin_failures.append(
            f"abstained_rate={abstained_rate:.4f} > max_abstention_rate={margins.max_abstention_rate}"
        )

    if margin_failures:
        triggered_stops.append(FAIL_MARGINS)
        failed_checks.extend(margin_failures)

    verdict = PASS_SHADOW_MARGINS
    for candidate_stop in STOP_PRECEDENCE:
        if candidate_stop in triggered_stops:
            verdict = candidate_stop
            break

    identities = {
        "first_stage_gguf_sha256s": sorted({r.first_stage_gguf_sha256 for r in row_list}),
        "first_stage_server_builds": sorted({r.first_stage_server_build for r in row_list}),
        "fallback_gguf_sha256s": sorted({r.fallback_gguf_sha256 for r in row_list}),
        "fallback_server_builds": sorted({r.fallback_server_build for r in row_list}),
    }

    return {
        "contract_version": SCHEMA_VERSION,
        "mode": mode,
        "verdict": verdict,
        "authority_granted": False,
        "shadow_only": True,
        "triggered_stops": triggered_stops,
        "failed_checks": failed_checks,
        "pinned_margins": margins.to_dict(),
        "margins_sha256": margins.pin_sha256(),
        "model_identities": identities,
        "denominators": {
            "n_total": n_total,
            "denominator_retained": True,
            "resolved_count": resolved_count,
            "invalid_count": invalid_count,
            "invalid_rate": invalid_rate,
            "first_stage_invalid_count": first_stage_invalid_count,
            "first_stage_invalid_rate": first_stage_invalid_rate,
            "fallback_invalid_count": fallback_invalid_count,
            "fallback_invalid_rate": fallback_invalid_rate,
            "abstained_count": abstained_count,
            "abstained_rate": abstained_rate,
            "threshold_accept_count": threshold_accept_count,
            "threshold_accept_rate": (threshold_accept_count / n_total) if n_total > 0 else 0.0,
            "fallback_count": fallback_count,
            "fallback_rate": (fallback_count / n_total) if n_total > 0 else 0.0,
            "rows_with_retries": rows_with_retries,
            "total_retries": total_retries,
        },
        "paired_quality": {
            "incumbent_correct": incumbent_correct_count,
            "cascade_correct": cascade_correct_count,
            "incumbent_accuracy": incumbent_accuracy,
            "incumbent_wilson_ci95": list(wilson_ci_95(incumbent_correct_count, n_total)),
            "cascade_accuracy": cascade_accuracy,
            "cascade_wilson_ci95": list(wilson_ci_95(cascade_correct_count, n_total)),
            "resolved_only_cascade_accuracy_diagnostic": (
                resolved_correct / resolved_count if resolved_count > 0 else None
            ),
            "quality_delta_pp": quality_delta_pp,
            "quality_drop_pp": quality_drop_pp,
            "paired_bootstrap_delta_ci95_pp": (
                list(bootstrap_delta_ci_pp) if bootstrap_delta_ci_pp is not None else None
            ),
            "contingency": {
                "a_both_correct": a_both_correct,
                "b_incumbent_only": b_incumbent_only,
                "c_cascade_only": c_cascade_only,
                "d_both_wrong": d_both_wrong,
            },
            "mcnemar": mcnemar,
        },
        "calibration": calibration,
        "coverage_risk_curve": coverage_risk_curve,
        "cost_and_latency": {
            "first_stage_tokens_total": first_stage_tokens_total,
            "fallback_tokens_total": fallback_tokens_total,
            "cascade_tokens_total": cascade_tokens_total,
            "incumbent_tokens_total": incumbent_tokens_total if incumbent_tokens_missing == 0 else None,
            "incumbent_tokens_missing_rows": incumbent_tokens_missing,
            "token_savings_frac": token_savings_frac,
            "sequential_e2e_latency_ms": seq_stats,
            "first_stage_latency_ms": fs_stats,
            "fallback_latency_ms_triggered": fb_stats,
            "incumbent_latency_ms": inc_lat_stats if incumbent_latency_missing == 0 else None,
            "incumbent_latency_missing_rows": incumbent_latency_missing,
            "latency_savings_frac": latency_savings_frac,
            "realized_cost_reduction_frac": realized_cost_reduction_frac,
            "latency_integrity_issues": latency_issues,
        },
        "per_slice": per_slice,
        "critical_slice_regressions": critical_regressions,
        "mvrec": {
            "frozen_fixture_id": fixture_id,
            "frozen_manifest_sha256": manifest_sha256,
            "policy_baseline": {"incumbent_authoritative": True},
            "per_item_raw_outputs_location": checkpoint_path,
            "heldout_split": heldout_split,
            "invalids_abstentions_retries_in_denominator": True,
            "predeclared_stop_rules": list(STOP_PRECEDENCE),
        },
    }


def build_dry_run_plan(
    *,
    margins: CascadeMargins,
    fixture_dir: Path = DEFAULT_CJ15_FIXTURE_DIR,
    input_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic CJ-16 dry-run execution plan without any model calls."""
    margins = _require_pinned_margins(margins)
    if input_jsonl is not None:
        loaded = load_workload_jsonl(input_jsonl)
        heldout_split = "custom_jsonl"
    else:
        loaded = load_and_validate_cj15_fixture(fixture_dir)
        heldout_split = "evaluation"

    slices: dict[str, int] = defaultdict(int)
    critical_count = 0
    for row in loaded["stress_rows"]:
        sname, is_crit = _row_slice_and_criticality(row, margins)
        slices[sname] += 1
        if is_crit:
            critical_count += 1

    return {
        "contract_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "authority_granted": False,
        "shadow_only": True,
        "model_calls_executed": 0,
        "pinned_margins": margins.to_dict(),
        "margins_sha256": margins.pin_sha256(),
        "fixture_id": loaded["fixture_id"],
        "fixture_schema_version": loaded["schema_version"],
        "manifest_sha256": loaded["manifest_sha256"],
        "heldout_split": heldout_split,
        "evaluation_rows": len(loaded["stress_rows"]),
        "calibration_reference_rows": len(loaded["source_rows"]),
        "critical_slice_rows": critical_count,
        "slices": dict(sorted(slices.items())),
        "stop_rules": list(STOP_PRECEDENCE),
    }


def _load_margins_from_args(args: argparse.Namespace) -> CascadeMargins:
    data: dict[str, Any] = {}
    if args.margins_json is not None:
        raw = json.loads(args.margins_json.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise UnpinnedMarginsError("--margins-json must contain a JSON object")
        data.update(raw)

    overrides = {
        "confidence_threshold": args.confidence_threshold,
        "max_quality_drop_pp": args.max_quality_drop_pp,
        "max_critical_slice_drop_pp": args.max_critical_slice_drop_pp,
        "max_ece": args.max_ece,
        "min_cost_reduction_frac": args.min_cost_reduction_frac,
        "max_invalid_rate": args.max_invalid_rate,
        "max_abstention_rate": args.max_abstention_rate,
    }
    for key, val in overrides.items():
        if val is not None:
            data[key] = val
    if args.critical_slice:
        data["critical_slices"] = list(args.critical_slice)
    return CascadeMargins.from_dict(data)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--dry-run", action="store_true", help="validate fixture and margins with zero calls")
    mode_group.add_argument("--replay-jsonl", type=Path, help="score recorded CascadeShadowRow JSONL offline")
    mode_group.add_argument("--live", action="store_true", help="execute sequential local cascade against HTTP endpoints")

    parser.add_argument("--fixture-dir", type=Path, default=DEFAULT_CJ15_FIXTURE_DIR)
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--checkpoint-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)

    parser.add_argument("--margins-json", type=Path, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--max-quality-drop-pp", type=float, default=None)
    parser.add_argument("--max-critical-slice-drop-pp", type=float, default=None)
    parser.add_argument("--max-ece", type=float, default=None)
    parser.add_argument("--min-cost-reduction-frac", type=float, default=None)
    parser.add_argument("--max-invalid-rate", type=float, default=None)
    parser.add_argument("--max-abstention-rate", type=float, default=None)
    parser.add_argument("--critical-slice", action="append", default=[])

    parser.add_argument("--first-stage-url", type=str, default=None)
    parser.add_argument("--fallback-url", type=str, default=None)
    parser.add_argument("--incumbent-url", type=str, default=None)
    parser.add_argument("--first-stage-model-path", type=Path, default=None)
    parser.add_argument("--first-stage-gguf-sha256", type=str, default=None)
    parser.add_argument("--first-stage-server-build", type=str, default=None)
    parser.add_argument("--fallback-model-path", type=Path, default=None)
    parser.add_argument("--fallback-gguf-sha256", type=str, default=None)
    parser.add_argument("--fallback-server-build", type=str, default=None)
    parser.add_argument("--query-incumbent-on-accept", action="store_true")
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-health-probe", action="store_true")
    parser.add_argument("--require-health", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        margins = _load_margins_from_args(args)
        if args.dry_run:
            report = build_dry_run_plan(
                margins=margins,
                fixture_dir=args.fixture_dir,
                input_jsonl=args.input_jsonl,
            )
        elif args.replay_jsonl is not None:
            rows = load_shadow_jsonl(args.replay_jsonl)
            report = evaluate_cascade_shadow(
                rows,
                margins,
                manifest_sha256=_sha256_file(args.replay_jsonl),
                fixture_id=args.replay_jsonl.name,
                mode="replay_jsonl",
                checkpoint_path=str(args.replay_jsonl),
                heldout_split="replay_jsonl",
            )
        else:
            if not args.first_stage_url or not args.fallback_url:
                raise CascadeShadowError("--live requires --first-stage-url and --fallback-url")
            report = run_live_cascade_shadow(
                margins=margins,
                first_stage_url=args.first_stage_url,
                fallback_url=args.fallback_url,
                first_stage_model_path=args.first_stage_model_path,
                first_stage_gguf_sha256=args.first_stage_gguf_sha256,
                first_stage_server_build=args.first_stage_server_build,
                fallback_model_path=args.fallback_model_path,
                fallback_gguf_sha256=args.fallback_gguf_sha256,
                fallback_server_build=args.fallback_server_build,
                fixture_dir=args.fixture_dir,
                input_jsonl=args.input_jsonl,
                checkpoint_path=args.checkpoint_jsonl,
                incumbent_url=args.incumbent_url,
                query_incumbent_on_accept=args.query_incumbent_on_accept,
                max_retries=args.max_retries,
                timeout_s=args.timeout_s,
                resume=not args.no_resume,
                probe_health=not args.skip_health_probe,
                require_health=args.require_health,
            )
    except UnpinnedMarginsError as exc:
        print(f"CJ-16 unpinned margins error: {exc}", file=sys.stderr)
        return 2
    except (CascadeShadowError, OSError, json.JSONDecodeError) as exc:
        print(f"CJ-16 error: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
