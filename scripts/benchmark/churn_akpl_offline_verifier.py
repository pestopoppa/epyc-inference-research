#!/usr/bin/env python3
"""Offline verifier slice for KEEPER-GRANT-CAP and AKPL-P1/P5/P6.

Covers zero-inference, read-only offline verification for ``handoffs/active/churn-pipeline.md``:
1. ``KEEPER-GRANT-CAP`` (lines 87-88):
   - Maximum grant length cap (``NON_RESUMABLE_MAX_GRANT_S = 43200`` s / 12 h) for
     non-resumable rows at publish and keeper allocation boundaries.
   - Warning on unmeasured estimates (``UNMEASURED_ESTIMATE_WARN_S = 3600`` s / 1 h,
     missing or provisional ``estimate_basis``, with gate-plan exemption).
2. ``AKPL-P1`` (lines 92-93):
   - Pure-function gate evaluator + zero-LLM verdict filer over ``RESULT.json`` +
     ``graph_kld_policy.json`` + bench/serving speed floors + PPL contract -> ``verdict.json``
     (``PASS|FAIL|NOISE|FUTILITY``, ``llm_turns == 0``, fail-closed NaN/Inf & missing metrics).
3. ``AKPL-P5`` (lines 98-99):
   - Mechanical ``handback-checklist.md`` verifier (``VERIFIED|UNVERIFIED`` stamp, content
     SHA-256, frozen production-tree guard, ephemeral scratch rejection, Vidya-quarantined
     default) + ``AK-FAILRULE-1`` failure classifier and ``pipeline_inbox`` auto-router with
     cheap-model fallback strictly gated on ``UNCLASSIFIED``.
4. ``AKPL-P6`` (lines 100-101):
   - Read-only unresolved ``gate:``/``hold``/``cap`` detector emitting structured 3-option
     operator decision packages with ``evt_<sha12>`` traceability IDs while strictly
     excluding operator-only production kernel promotion ratification signing.

Zero GPU/CPU inference, zero live server calls, zero edits to ``scripts/coordination/**``
or ``scripts/kernel_rnd/autokernel/loop/**``. Pure Python stdlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
EPYC_ROOT = Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.kernel_rnd.autokernel import decision_detector as dd  # noqa: E402
from scripts.kernel_rnd.autokernel import handback_verifier as hv  # noqa: E402
from scripts.kernel_rnd.autokernel.history_replay import (  # noqa: E402
    akpl_p1_gate_evaluator as akpl_p1,
)

SCHEMA_VERSION = "epyc.churn_akpl_offline_verifier.v1"
KEEPER_GRANT_CAP_SCHEMA = "epyc.keeper_grant_cap.v1"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"

# KEEPER-GRANT-CAP canonical constants (rowflow.py:2565-2571)
NON_RESUMABLE_MAX_GRANT_S = 12 * 3600
UNMEASURED_ESTIMATE_WARN_S = 3600
BOOK_K = 0.75
WINDOW_MARGIN_MULT = 1.2
WINDOW_MARGIN_CONST_S = 300
MAX_REFUSAL_FAILS = dd.MAX_REFUSAL_FAILS

_LONG_DIGIT_RE = re.compile(r"\b[0-9]{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:")
_TMP_PATH_RE = re.compile(r"(?:^|[^A-Za-z0-9_.-])(?:/tmp/|/var/tmp/|/dev/shm/)")
_EVT_ID_RE = re.compile(r"^evt_[0-9a-f]{12}$")


class VerifierError(ValueError):
    """Fail-closed verifier contract error."""


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_nonneg_int(value: Any, name: str) -> int:
    if not _is_finite_number(value):
        raise VerifierError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if fval < 0:
        raise VerifierError(f"{name} must be >= 0, got {value!r}")
    return int(round(fval))


def sanitize_floats(obj: Any, *, decimals: int = 6) -> Any:
    """Recursively round finite floats to <= ``decimals`` places; fail on NaN/Inf."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise VerifierError(f"non-finite float encountered: {obj!r}")
        rounded = round(obj, decimals)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, Mapping):
        return {str(k): sanitize_floats(v, decimals=decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_floats(item, decimals=decimals) for item in obj]
    raise VerifierError(f"unsupported JSON value type: {type(obj).__name__}")


def _check_decimal_precision(obj: Any, *, max_decimals: int, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}:non_finite")
        else:
            s = f"{obj:.12f}".rstrip("0").rstrip(".")
            if "." in s and len(s.split(".", 1)[1]) > max_decimals:
                bad.append(f"{path}:{obj}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            bad.extend(_check_decimal_precision(v, max_decimals=max_decimals, path=f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            bad.extend(_check_decimal_precision(item, max_decimals=max_decimals, path=f"{path}[{idx}]"))
    return bad


def audit_json_hygiene(payload: Mapping[str, Any], *, max_decimals: int = 6) -> dict[str, Any]:
    """Audit receipt JSON against campaign hygiene rules."""
    serialized = json.dumps(payload, sort_keys=True)
    tmp_hits = _TMP_PATH_RE.findall(serialized)
    digit_hits = _LONG_DIGIT_RE.findall(serialized)
    belief_hits = _BELIEF_TAG_RE.findall(serialized)
    excess_decimals = _check_decimal_precision(payload, max_decimals=max_decimals)
    pushed_ok = payload.get("pushed") is False or "pushed" not in payload
    passed = (
        not tmp_hits
        and not digit_hits
        and not belief_hits
        and not excess_decimals
        and pushed_ok
    )
    return {
        "hygiene_passed": passed,
        "tmp_path_count": len(tmp_hits),
        "long_digit_token_count": len(digit_hits),
        "belief_tag_count": len(belief_hits),
        "excess_decimal_count": len(excess_decimals),
        "pushed_is_false_or_absent": pushed_ok,
    }


# ---------------------------------------------------------------------------
# (a) KEEPER-GRANT-CAP
# ---------------------------------------------------------------------------


def cap_non_resumable_window(
    window_s: int | float,
    resumable: bool,
    max_grant_s: int = NON_RESUMABLE_MAX_GRANT_S,
) -> tuple[int, bool]:
    """Cap a non-resumable row's grant window to ``max_grant_s``.

    Resumable rows and ``max_grant_s <= 0`` remain uncapped. Fail-closed on
    non-finite or negative inputs.
    """
    if isinstance(resumable, (int, float)) and not isinstance(resumable, bool):
        raise VerifierError(f"resumable must be bool, got {resumable!r}")
    win = _require_nonneg_int(window_s, "window_s")
    if not _is_finite_number(max_grant_s):
        raise VerifierError(f"max_grant_s must be finite, got {max_grant_s!r}")
    cap = int(round(float(max_grant_s)))
    if bool(resumable) or cap <= 0 or win <= cap:
        return win, False
    return cap, True


def compute_book_s(
    estimate_s: int | float,
    min_window_s: int | float = 0,
    window_s: int | float | None = None,
) -> int:
    """Compute ``book_s = clamp(estimate_s * 0.75, min_window_s, window_s)``."""
    est = _require_nonneg_int(estimate_s, "estimate_s")
    lo = _require_nonneg_int(min_window_s, "min_window_s")
    hi = _require_nonneg_int(window_s, "window_s") if window_s is not None else 0
    if hi and lo > hi:
        raise VerifierError(f"min_window_s ({lo}) exceeds window_s ({hi})")
    raw = max(est * BOOK_K, float(lo))
    return int(min(raw, float(hi)) if hi else raw)


def estimate_unmeasured_warning(
    spec: Mapping[str, Any],
    *,
    warn_above_s: int | None = UNMEASURED_ESTIMATE_WARN_S,
) -> str | None:
    """Return a warning string when ``estimate_s`` lacks a measured ``estimate_basis``."""
    if not isinstance(spec, Mapping):
        raise VerifierError("spec must be a mapping")
    est_raw = spec.get("estimate_s", 0)
    est = _require_nonneg_int(est_raw, "estimate_s")
    basis = spec.get("estimate_basis")
    if basis is not None and not isinstance(basis, Mapping):
        raise VerifierError(f"estimate_basis must be a mapping when provided, got {type(basis).__name__}")
    gen = spec.get("generator")
    if gen is not None and not isinstance(gen, Mapping):
        raise VerifierError(f"generator must be a mapping when provided, got {type(gen).__name__}")

    gate_plan = bool(gen and gen.get("profile") == "gate" and basis and basis.get("units"))
    if gate_plan:
        return None

    thresh = 0 if warn_above_s is None else _require_nonneg_int(warn_above_s, "warn_above_s")
    is_ak = str(spec.get("owner") or "").startswith("autokernel")
    if not is_ak and est <= thresh:
        return None
    if est <= 0:
        return None

    if not basis:
        return (
            f"estimate-unmeasured: estimate_s={est}s has no estimate_basis "
            "(unmeasured estimate; add estimate_basis from a smoke measurement)"
        )
    if basis.get("provisional"):
        return (
            f"estimate-unmeasured: estimate_s={est}s uses a provisional estimate_basis "
            "(unmeasured until re-booked from smoke)"
        )
    return None


def evaluate_keeper_grant_cap(
    spec: Mapping[str, Any],
    *,
    max_grant_s: int = NON_RESUMABLE_MAX_GRANT_S,
    warn_above_s: int = UNMEASURED_ESTIMATE_WARN_S,
    mode: str = "publish",
) -> dict[str, Any]:
    """Evaluate KEEPER-GRANT-CAP rules at ``publish`` or ``keeper`` boundary.

    - Non-resumable rows with ``estimate_s > max_grant_s`` are refused at ``publish``
      unless ``resumable=True``.
    - Non-resumable rows whose margin-padded ``window_s > max_grant_s`` are capped to
      ``max_grant_s`` with a ``grant-cap:`` warning.
    - Unmeasured estimates (> ``warn_above_s``, or autokernel rows without measured
      ``estimate_basis``) emit an ``estimate-unmeasured:`` warning.
    """
    if mode not in ("publish", "keeper"):
        raise VerifierError(f"mode must be 'publish' or 'keeper', got {mode!r}")
    if not isinstance(spec, Mapping):
        raise VerifierError("spec must be a mapping")

    if "estimate_s" not in spec or spec["estimate_s"] is None:
        raise VerifierError("estimate_s is required")
    est = _require_nonneg_int(spec["estimate_s"], "estimate_s")
    if est <= 0:
        raise VerifierError(f"estimate_s must be > 0, got {spec['estimate_s']!r}")

    resumable_raw = spec.get("resumable", False)
    if not isinstance(resumable_raw, bool):
        raise VerifierError(f"resumable must be a bool, got {resumable_raw!r}")
    resumable = resumable_raw

    min_win = _require_nonneg_int(spec.get("min_window_s", 0), "min_window_s")
    raw_win = (
        _require_nonneg_int(spec["window_s"], "window_s")
        if spec.get("window_s") is not None
        else int(round(WINDOW_MARGIN_MULT * est + WINDOW_MARGIN_CONST_S))
    )

    if not _is_finite_number(max_grant_s) or int(round(float(max_grant_s))) < 0:
        raise VerifierError(f"max_grant_s must be non-negative finite, got {max_grant_s!r}")
    cap = int(round(float(max_grant_s)))

    warnings: list[str] = []
    unmeasured_warn = estimate_unmeasured_warning(spec, warn_above_s=warn_above_s)
    if unmeasured_warn:
        warnings.append(unmeasured_warn)

    if mode == "publish" and not resumable and cap > 0 and est > cap:
        return {
            "schema": KEEPER_GRANT_CAP_SCHEMA,
            "mode": mode,
            "row_id": str(spec.get("id") or ""),
            "admitted": False,
            "decision": "REFUSED",
            "reason_code": "NON_RESUMABLE_ESTIMATE_EXCEEDS_MAX_GRANT_S",
            "reason": (
                f"estimate_s {est}s > non-resumable max grant {cap}s "
                f"(NON_RESUMABLE_MAX_GRANT_S={cap}s); declare resumable: true or reduce work"
            ),
            "estimate_s": est,
            "raw_window_s": raw_win,
            "capped_window_s": cap,
            "was_capped": True,
            "book_s": None,
            "resumable": resumable,
            "max_grant_s": cap,
            "unmeasured_warning": bool(unmeasured_warn),
            "warnings": warnings,
        }

    capped_win, was_capped = cap_non_resumable_window(raw_win, resumable=resumable, max_grant_s=cap)
    if min_win > capped_win:
        return {
            "schema": KEEPER_GRANT_CAP_SCHEMA,
            "mode": mode,
            "row_id": str(spec.get("id") or ""),
            "admitted": False,
            "decision": "REFUSED",
            "reason_code": "MIN_WINDOW_EXCEEDS_MAX_GRANT_S",
            "reason": f"min_window_s {min_win}s > capped window {capped_win}s",
            "estimate_s": est,
            "raw_window_s": raw_win,
            "capped_window_s": capped_win,
            "was_capped": was_capped,
            "book_s": None,
            "resumable": resumable,
            "max_grant_s": cap,
            "unmeasured_warning": bool(unmeasured_warn),
            "warnings": warnings,
        }

    if was_capped:
        warnings.append(
            f"grant-cap: window_s {raw_win}s capped to {capped_win}s "
            f"(NON_RESUMABLE_MAX_GRANT_S={cap}s)"
        )

    booked = compute_book_s(est, min_window_s=min_win, window_s=capped_win)
    return {
        "schema": KEEPER_GRANT_CAP_SCHEMA,
        "mode": mode,
        "row_id": str(spec.get("id") or ""),
        "admitted": True,
        "decision": "CAPPED_AND_ADMITTED" if was_capped else "ADMITTED",
        "reason_code": "OK_CAPPED" if was_capped else "OK",
        "reason": "capped to non-resumable max grant" if was_capped else "admitted within grant cap",
        "estimate_s": est,
        "raw_window_s": raw_win,
        "capped_window_s": capped_win,
        "was_capped": was_capped,
        "book_s": booked,
        "resumable": resumable,
        "max_grant_s": cap,
        "unmeasured_warning": bool(unmeasured_warn),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# (b) AKPL-P1: Pure-function gate evaluator + zero-LLM verdict filer
# ---------------------------------------------------------------------------


def load_akpl_p1_defaults(research_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load canonical AKPL-P1 policy inputs read-only."""
    kld_path = research_root / "scripts" / "kernel_rnd" / "autokernel" / "loop" / "graph_kld_policy.json"
    if kld_path.is_file():
        kld_policy = akpl_p1.load_kld_policy(kld_path)
    else:
        kld_policy = akpl_p1.load_kld_policy()
    return {
        "kld_policy": kld_policy,
        "bench_floors": akpl_p1.default_bench_floors(),
        "ppl_contract": akpl_p1.default_ppl_contract(),
        "futility_cfg": akpl_p1.default_futility_cfg(),
    }


def evaluate_akpl_p1_result(
    result: Mapping[str, Any] | None,
    *,
    kld_policy: Mapping[str, Any] | None = None,
    bench_floors: Mapping[str, Any] | None = None,
    ppl_contract: Mapping[str, Any] | None = None,
    futility_cfg: Mapping[str, Any] | None = None,
    ended: Mapping[str, str] | None = None,
    row: str | None = None,
    backend: str | None = None,
    lifecycle: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-function AKPL-P1 gate evaluator wrapper with strict schema validation."""
    verdict = akpl_p1.evaluate_result(
        result,
        kld_policy=kld_policy,
        bench_floors=bench_floors,
        ppl_contract=ppl_contract,
        futility_cfg=futility_cfg,
        ended=ended,
        row=row,
        backend=backend,
        lifecycle=lifecycle,
        manifest=manifest,
    )
    errs = akpl_p1.validate_verdict(verdict)
    if errs:
        raise VerifierError(f"AKPL-P1 verdict schema violation: {'; '.join(errs)}")
    if verdict.get("llm_turns") != 0:
        raise VerifierError(f"AKPL-P1 verdict must have llm_turns == 0, got {verdict.get('llm_turns')!r}")
    return verdict


def file_akpl_p1_verdict(
    result_path: Path | str,
    out_verdict_path: Path | str | None = None,
    *,
    ended_path: Path | str | None = None,
    manifest_path: Path | str | None = None,
    row: str | None = None,
    backend: str | None = None,
    successor: str | None = None,
    kld_policy: Mapping[str, Any] | None = None,
    bench_floors: Mapping[str, Any] | None = None,
    ppl_contract: Mapping[str, Any] | None = None,
    futility_cfg: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate ``RESULT.json`` and atomically file ``verdict.json`` with 0 LLM turns."""
    verdict = akpl_p1.file_verdict(
        result_path,
        out_verdict_path,
        ended_path=ended_path,
        manifest_path=manifest_path,
        row=row,
        backend=backend,
        successor=successor,
        kld_policy=kld_policy,
        bench_floors=bench_floors,
        ppl_contract=ppl_contract,
        futility_cfg=futility_cfg,
        dry_run=dry_run,
    )
    errs = akpl_p1.validate_verdict(verdict)
    if errs:
        raise VerifierError(f"AKPL-P1 filed verdict schema violation: {'; '.join(errs)}")
    if out_verdict_path is not None and not dry_run:
        out_p = Path(out_verdict_path)
        if not out_p.is_file():
            raise VerifierError(f"expected verdict file missing after write: {out_p}")
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        roundtrip_errs = akpl_p1.validate_verdict(loaded)
        if roundtrip_errs:
            raise VerifierError(f"filed verdict round-trip validation failed: {'; '.join(roundtrip_errs)}")
    return verdict


# ---------------------------------------------------------------------------
# (c) AKPL-P5: Mechanical hand-back verifier + AK-FAILRULE-1 classifier
# ---------------------------------------------------------------------------


def verify_akpl_p5_handback(
    payload: str | Path | Mapping[str, Any] | list[dict[str, Any]],
    *,
    repo: str | Path = EPYC_ROOT,
    flags: str | Path | None = None,
    base_dir: str | Path | None = None,
    require_belief_tag: bool = False,
    check_live_prod_git: bool = False,
) -> dict[str, Any]:
    """Mechanically verify a hand-back payload or receipt against ``handback-checklist.md``."""
    ctx = hv.HandbackContext(
        repo=str(repo),
        flags=str(flags) if flags is not None else hv.DEFAULT_FLAGS,
        rerun_tests=False,
        fetch_git=False,
        require_belief_tag=require_belief_tag,
        check_live_prod_git=check_live_prod_git,
        base_dir=str(base_dir) if base_dir is not None else None,
    )
    stamp = hv.verify_handback(payload, ctx=ctx)
    data = stamp.to_dict()
    if data.get("schema") != hv.HANDBACK_STAMP_SCHEMA:
        raise VerifierError(f"unexpected handback stamp schema: {data.get('schema')!r}")
    if data.get("stamp") not in ("VERIFIED", "UNVERIFIED"):
        raise VerifierError(f"invalid handback stamp value: {data.get('stamp')!r}")
    if data.get("llm_turns") != 0:
        raise VerifierError(f"handback verifier must use 0 llm_turns, got {data.get('llm_turns')!r}")
    return data


def classify_akpl_p5_failure(
    record: Mapping[str, Any] | str,
    *,
    launcher_text: str | None = None,
    row_dir: str | None = None,
    source: str = "auto",
    fallback: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None = None,
    attempt_count: int = 0,
    max_auto_retries: int = 0,
) -> dict[str, Any]:
    """Classify a failure record via ``AK-FAILRULE-1`` and verify routing invariants."""
    res = hv.classify_failure(
        record,
        launcher_text=launcher_text,
        row_dir=row_dir,
        source=source,
        fallback=fallback,
        attempt_count=attempt_count,
        max_auto_retries=max_auto_retries,
    )
    data = res.to_dict()
    routing = data.get("routing") or {}
    if data.get("side") == "harness":
        if routing.get("route_target") not in ("pipeline_inbox", "retry_queue"):
            raise VerifierError(f"harness failure routed to invalid target: {routing.get('route_target')!r}")
        if routing.get("consumes_main_thread_turn") is not False:
            raise VerifierError("harness failure routing must never consume a main-thread turn")
    elif data.get("side") == "candidate":
        if routing.get("route_target") != "owner_session":
            raise VerifierError(f"candidate failure must route to owner_session, got {routing.get('route_target')!r}")
    return data


# ---------------------------------------------------------------------------
# (d) AKPL-P6: Read-only decision-needed detector + 3-option package audit
# ---------------------------------------------------------------------------


def audit_decision_package_contract(event: Mapping[str, Any]) -> list[str]:
    """Validate a single ``DecisionDetectorEvent`` dict against the 3-option contract."""
    errs: list[str] = []
    if event.get("schema") != dd.DETECTOR_EVENT_SCHEMA:
        errs.append(f"bad schema: {event.get('schema')!r}")
    ev_id = str(event.get("event_id") or "")
    if not _EVT_ID_RE.match(ev_id):
        errs.append(f"invalid event_id: {ev_id!r}")
    if event.get("trigger_class") not in dd.TRIGGER_CLASSES:
        errs.append(f"invalid trigger_class: {event.get('trigger_class')!r}")
    if event.get("promotion_out_of_scope") is not False:
        errs.append("promotion_out_of_scope item leaked into emitted events")

    evid = event.get("evidence")
    if not isinstance(evid, list) or not evid:
        errs.append("evidence list must be non-empty")
    else:
        for idx, ref in enumerate(evid):
            if not isinstance(ref, Mapping) or not str(ref.get("path") or "").strip():
                errs.append(f"evidence[{idx}] missing path")
            elif _TMP_PATH_RE.search(str(ref["path"])):
                errs.append(f"evidence[{idx}] leaks ephemeral tmp path: {ref['path']!r}")

    pkg = event.get("package")
    if not isinstance(pkg, Mapping):
        errs.append("package must be a mapping")
        return errs
    for field in ("context", "question", "header", "recommended_option", "recommendation_rationale", "default_if_no_choice"):
        if not str(pkg.get(field) or "").strip():
            errs.append(f"package.{field} must be non-empty")
    opts = pkg.get("options")
    if not isinstance(opts, list) or len(opts) != 3:
        errs.append(f"package.options must have length 3, got {len(opts) if isinstance(opts, list) else type(opts).__name__}")
    else:
        keys = [o.get("key") for o in opts if isinstance(o, Mapping)]
        if keys != ["A", "B", "C"]:
            errs.append(f"package.options keys must be ['A', 'B', 'C'], got {keys!r}")
        rec_opts = [o for o in opts if isinstance(o, Mapping) and o.get("recommended") is True]
        if len(rec_opts) != 1 or rec_opts[0].get("key") != "A" or "(Recommended)" not in str(rec_opts[0].get("label") or ""):
            errs.append("option A must be the sole recommended option with '(Recommended)' label")
        for idx, opt in enumerate(opts):
            if not isinstance(opt, Mapping):
                errs.append(f"options[{idx}] not a mapping")
                continue
            for req in ("label", "summary", "tradeoffs", "reversibility", "blast_radius"):
                if not str(opt.get(req) or "").strip():
                    errs.append(f"options[{idx}].{req} must be non-empty")
    return errs


def detect_akpl_p6_decisions(
    workspace_root: str | Path = EPYC_ROOT,
    *,
    holds_path: str | Path | None = None,
    d9_patches_dir: str | Path | None = None,
    flags_dir: str | Path | None = None,
    owner_filter: str | None = None,
    include_rowflow_caps: bool = False,
) -> dict[str, Any]:
    """Run read-only AKPL-P6 detector and audit every emitted 3-option package."""
    report = dd.detect_decisions(
        workspace_root,
        holds_path=holds_path,
        d9_patches_dir=d9_patches_dir,
        flags_dir=flags_dir,
        owner_filter=owner_filter,
        include_rowflow_caps=include_rowflow_caps,
    )
    rep_dict = report.to_dict()
    if rep_dict.get("read_only") is not True:
        raise VerifierError("AKPL-P6 detector report must declare read_only=True")
    if rep_dict.get("never_sends") is not True:
        raise VerifierError("AKPL-P6 detector report must declare never_sends=True")
    if rep_dict.get("promotion_signing_excluded") is not True:
        raise VerifierError("AKPL-P6 detector report must exclude promotion signing")
    if rep_dict.get("llm_turns") != 0:
        raise VerifierError("AKPL-P6 detector must use 0 llm_turns")

    contract_errors: list[dict[str, Any]] = []
    for ev in rep_dict.get("events", []):
        ev_errs = audit_decision_package_contract(ev)
        if ev_errs:
            contract_errors.append({"event_id": ev.get("event_id"), "errors": ev_errs})

    rep_dict["contract_audit"] = {
        "events_checked": len(rep_dict.get("events", [])),
        "contract_error_count": len(contract_errors),
        "contract_errors": contract_errors[:10],
        "all_packages_valid": len(contract_errors) == 0,
    }
    return rep_dict


def audit_akpl_p6_question_traceability(
    questions: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit whether every AskUserQuestion traces to a detector ``evt_<sha12>`` ID."""
    return dd.audit_ask_user_questions(questions, events)


# ---------------------------------------------------------------------------
# Read-only on-disk audits + deterministic --self-test
# ---------------------------------------------------------------------------


def audit_on_disk_akpl_artifacts(
    *,
    research_root: Path = REPO_ROOT,
    epyc_root: Path = EPYC_ROOT,
) -> dict[str, Any]:
    """Run strictly read-only on-disk audits of policy, receipts, and handoffs."""
    kld_path = research_root / "scripts" / "kernel_rnd" / "autokernel" / "loop" / "graph_kld_policy.json"
    kld_audit: dict[str, Any] = {"present": kld_path.is_file()}
    if kld_path.is_file():
        kld_raw = json.loads(kld_path.read_text(encoding="utf-8"))
        kld_audit["schema"] = kld_raw.get("schema")
        kld_audit["ratification"] = kld_raw.get("ratification")
        kld_audit["policy_sha256"] = sha256_file(kld_path)
        gpu_specs = kld_raw.get("backends", {}).get("gpu", [])
        cpu_specs = kld_raw.get("backends", {}).get("cpu", [])
        kld_audit["gpu_models"] = [s.get("model") for s in gpu_specs if isinstance(s, Mapping)]
        kld_audit["cpu_models"] = [s.get("model") for s in cpu_specs if isinstance(s, Mapping)]

    p1_receipt = research_root / "data" / "c26-campaign-20261130" / "AKPL-P1.json"
    p5_p6_receipt = research_root / "data" / "c26-campaign-20261130" / "AKPL-P5-P6.json"
    receipts_audit: dict[str, Any] = {
        "akpl_p1_receipt_present": p1_receipt.is_file(),
        "akpl_p5_p6_receipt_present": p5_p6_receipt.is_file(),
    }
    if p1_receipt.is_file():
        p1_data = json.loads(p1_receipt.read_text(encoding="utf-8"))
        receipts_audit["akpl_p1_sha256"] = sha256_file(p1_receipt)
        receipts_audit["akpl_p1_evaluator_schema"] = p1_data.get("evaluator_schema")
        receipts_audit["akpl_p1_d9_boundary_clean"] = bool(
            (p1_data.get("coordination_wiring") or {}).get("d9_boundary_clean")
        )
    if p5_p6_receipt.is_file():
        p5_data = json.loads(p5_p6_receipt.read_text(encoding="utf-8"))
        receipts_audit["akpl_p5_p6_sha256"] = sha256_file(p5_p6_receipt)
        p5_replay = p5_data.get("akpl_p5_historical_replay") or {}
        p5_ds = p5_replay.get("datasets") or {}
        receipts_audit["akpl_p5_result_coverage"] = (p5_ds.get("ak_result_json") or {}).get("rule_coverage_rate")
        receipts_audit["akpl_p5_dryrun_top_coverage"] = (p5_ds.get("dryrun_top_level_fails") or {}).get(
            "rule_coverage_rate"
        )
        p6_scan = p5_data.get("akpl_p6_live_scan") or {}
        receipts_audit["akpl_p6_recorded_events"] = p6_scan.get("total_events")
        receipts_audit["akpl_p6_recorded_excluded_promo"] = p6_scan.get("excluded_promotion_count")

    # Read-only scan of live epyc-root handoffs & holds.yaml (never include raw ephemeral paths)
    p6_live_audit: dict[str, Any] = {"handoffs_dir_present": (epyc_root / "handoffs" / "active").is_dir()}
    if p6_live_audit["handoffs_dir_present"]:
        p6_rep = detect_akpl_p6_decisions(epyc_root, include_rowflow_caps=False)
        p6_live_audit.update(
            {
                "scanned_handoff_files": p6_rep["scanned_handoff_files"],
                "scanned_open_boxes": p6_rep["scanned_open_boxes"],
                "scanned_holds": p6_rep["scanned_holds"],
                "total_events": p6_rep["total_events"],
                "counts_by_trigger_class": p6_rep["counts_by_trigger_class"],
                "counts_by_subkind": p6_rep["counts_by_subkind"],
                "excluded_promotion_count": p6_rep["excluded_promotion_count"],
                "all_packages_valid": p6_rep["contract_audit"]["all_packages_valid"],
                "contract_error_count": p6_rep["contract_audit"]["contract_error_count"],
            }
        )

    return {
        "graph_kld_policy": kld_audit,
        "prior_campaign_receipts": receipts_audit,
        "akpl_p6_workspace_scan": p6_live_audit,
    }


def run_self_test(
    *,
    research_root: Path = REPO_ROOT,
    epyc_root: Path = EPYC_ROOT,
) -> dict[str, Any]:
    """Execute deterministic positive, negative, and fail-closed checks across all 4 slices."""
    defaults = load_akpl_p1_defaults(research_root)
    kld_pol = defaults["kld_policy"]
    bench_fl = defaults["bench_floors"]
    ppl_ctr = defaults["ppl_contract"]
    fut_cfg = defaults["futility_cfg"]

    # 1. KEEPER-GRANT-CAP synthetic checks
    cap_52h_refused = evaluate_keeper_grant_cap(
        {"id": "syn-52h-nonresumable", "estimate_s": 52 * 3600, "resumable": False},
        mode="publish",
    )
    if cap_52h_refused["admitted"] or cap_52h_refused["reason_code"] != "NON_RESUMABLE_ESTIMATE_EXCEEDS_MAX_GRANT_S":
        raise VerifierError("KEEPER-GRANT-CAP self-test failed: 52h non-resumable not refused at publish")

    cap_52h_keeper = evaluate_keeper_grant_cap(
        {"id": "syn-52h-legacy", "estimate_s": 52 * 3600, "window_s": 52 * 3600, "resumable": False},
        mode="keeper",
    )
    if not cap_52h_keeper["admitted"] or cap_52h_keeper["capped_window_s"] != NON_RESUMABLE_MAX_GRANT_S:
        raise VerifierError("KEEPER-GRANT-CAP self-test failed: keeper mode did not cap 52h window to 12h")

    cap_margin = evaluate_keeper_grant_cap(
        {"id": "syn-margin-cap", "estimate_s": 40000, "resumable": False},
        mode="publish",
    )
    if not cap_margin["admitted"] or cap_margin["capped_window_s"] != NON_RESUMABLE_MAX_GRANT_S or not cap_margin["was_capped"]:
        raise VerifierError("KEEPER-GRANT-CAP self-test failed: margin-padded window not capped to 12h")

    cap_resumable = evaluate_keeper_grant_cap(
        {"id": "syn-resumable-52h", "estimate_s": 52 * 3600, "resumable": True, "estimate_basis": {"units": 10}},
        mode="publish",
    )
    if not cap_resumable["admitted"] or cap_resumable["was_capped"] or cap_resumable["unmeasured_warning"]:
        raise VerifierError("KEEPER-GRANT-CAP self-test failed: resumable measured row unexpectedly capped/warned")

    # 2. AKPL-P1 synthetic checks (PASS, FAIL, NOISE, FUTILITY, file_verdict round-trip)
    floor_model = str(bench_fl.get("floor_model") or "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M")
    p1_pass = evaluate_akpl_p1_result(
        {
            "complete": True,
            "verdict": "KEEP",
            "kld": {
                "q38_27b": {"mean_kld": 0.0012, "dppl_pct": 0.15, "agreement": 0.992},
                "q38fn": {"same_top1_pct": 95.5, "dppl_pct": 0.12},
            },
            "speed": {"surface": "tg128", "model": floor_model, "pairs": 5, "effect_pct": 3.5},
        },
        kld_policy=kld_pol,
        bench_floors=bench_fl,
        ppl_contract=ppl_ctr,
        futility_cfg=fut_cfg,
        backend="gpu",
    )
    if p1_pass["verdict"] != "PASS" or p1_pass["llm_turns"] != 0:
        raise VerifierError(f"AKPL-P1 PASS control failed: {p1_pass}")

    p1_fail_kld = evaluate_akpl_p1_result(
        {
            "complete": True,
            "verdict": "KEEP",
            "kld": {
                "q38_27b": {"mean_kld": 0.0045, "dppl_pct": 0.15, "agreement": 0.992},
                "q38fn": {"same_top1_pct": 95.5, "dppl_pct": 0.12},
            },
        },
        kld_policy=kld_pol,
        bench_floors=bench_fl,
        ppl_contract=ppl_ctr,
        futility_cfg=fut_cfg,
        backend="gpu",
    )
    if p1_fail_kld["verdict"] != "FAIL" or p1_fail_kld["gate_id"] != "kld.27b.max":
        raise VerifierError(f"AKPL-P1 KLD FAIL control failed: {p1_fail_kld}")

    p1_noise = evaluate_akpl_p1_result(
        {
            "complete": True,
            "verdict": "KEEP",
            "kld": {
                "q38_27b": {"mean_kld": 0.001, "dppl_pct": 0.1, "agreement": 0.995},
                "q38fn": {"same_top1_pct": 96.0},
            },
            "speed": {"surface": "tg128", "model": floor_model, "pairs": 5, "effect_pct": 1.1},
        },
        kld_policy=kld_pol,
        bench_floors=bench_fl,
        ppl_contract=ppl_ctr,
        futility_cfg=fut_cfg,
        backend="gpu",
    )
    if p1_noise["verdict"] != "NOISE":
        raise VerifierError(f"AKPL-P1 NOISE control failed: {p1_noise}")

    p1_fut_harness = evaluate_akpl_p1_result(
        {"complete": True, "verdict": "FUTILITY_WITNESS", "polar": "FAIL"},
        kld_policy=kld_pol,
        bench_floors=bench_fl,
        ppl_contract=ppl_ctr,
        futility_cfg=fut_cfg,
        backend="gpu",
    )
    if p1_fut_harness["verdict"] != "FUTILITY" or p1_fut_harness["gate_id"] != "declared.harness_failure":
        raise VerifierError(f"AKPL-P1 FUTILITY harness control failed: {p1_fut_harness}")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        res_p = td_path / "RESULT.json"
        verd_p = td_path / "verdict.json"
        res_p.write_text(
            json.dumps(
                {
                    "complete": True,
                    "verdict": "KEEP",
                    "kld": {"q38_27b": {"mean_kld": 0.001, "dppl_pct": 0.1, "agreement": 0.991}},
                }
            ),
            encoding="utf-8",
        )
        filed_v = file_akpl_p1_verdict(
            res_p,
            verd_p,
            kld_policy=kld_pol,
            bench_floors=bench_fl,
            ppl_contract=ppl_ctr,
            futility_cfg=fut_cfg,
            backend="gpu",
        )
        if filed_v["verdict"] != "PASS" or not verd_p.is_file():
            raise VerifierError("AKPL-P1 file_verdict round-trip failed")

        # 3. AKPL-P5 synthetic hand-back verifier + failure classifier
        durable_rel = "scripts/kernel_rnd/autokernel/loop/graph_kld_policy.json"
        durable_abs = research_root / durable_rel
        art_sha = sha256_file(durable_abs)
        hb_ok = verify_akpl_p5_handback(
            {
                "artifacts": [{"path": durable_rel, "sha256": art_sha}],
                "claims": [{"type": "tests", "passed": 12, "failed": 0, "errors": 0}],
            },
            repo=research_root,
            base_dir=research_root,
        )
        if hb_ok["stamp"] != "VERIFIED":
            raise VerifierError(f"AKPL-P5 positive handback failed: {hb_ok}")

        hb_bad_prod = verify_akpl_p5_handback(
            {"touched_paths": ["/mnt/raid0/llm/llama.cpp/ggml/src/ggml.c"]},
            repo=research_root,
            base_dir=td_path,
        )
        if hb_bad_prod["stamp"] != "UNVERIFIED" or "HB-PROD-TREE-UNTOUCHED" not in hb_bad_prod["failing_rule_ids"]:
            raise VerifierError(f"AKPL-P5 production guard negative control failed: {hb_bad_prod}")

        hb_empty = verify_akpl_p5_handback({}, repo=research_root, base_dir=td_path)
        if hb_empty["stamp"] != "UNVERIFIED" or "HB-CLAIMS-PRESENT" not in hb_empty["failing_rule_ids"]:
            raise VerifierError(f"AKPL-P5 empty handback fail-closed control failed: {hb_empty}")

        # 4. AKPL-P6 synthetic read-only detector (unresolved gate, active hold, D9/cap, promo exclusion)
        syn_ws = td_path / "ws"
        handoffs_dir = syn_ws / "handoffs" / "active"
        handoffs_dir.mkdir(parents=True)
        (handoffs_dir / "churn-pipeline.md").write_text(
            "**Owner**: pipeline-mgmt\n"
            "- [ ] **GATE-OPEN-BOX** blocked task · gate: MISSING-GATE-ID\n"
            "- [ ] **CAP-BOX** [non-inference] Needs D9-ack for refusal-cap boundary.\n",
            encoding="utf-8",
        )
        (handoffs_dir / "v11-promotion-checklist.md").write_text(
            "**Owner**: operator\n"
            "- [ ] **V11-PROMOTE-SIGN** operator signs promotion package for production kernel promotion.\n",
            encoding="utf-8",
        )
        (handoffs_dir / "holds.yaml").write_text(
            "holds:\n"
            "  - id: syn-hold-1\n"
            "    scope: loop-launch\n"
            "    launch_only: true\n"
            "    reason: bounded self-test hold\n"
            "    boxes: [GATE-OPEN-BOX]\n",
            encoding="utf-8",
        )
        p6_syn = detect_akpl_p6_decisions(syn_ws, include_rowflow_caps=False)
        if (
            p6_syn["total_events"] < 3
            or p6_syn["excluded_promotion_count"] != 1
            or not p6_syn["contract_audit"]["all_packages_valid"]
        ):
            raise VerifierError(f"AKPL-P6 synthetic detector check failed: {p6_syn}")
        trace = audit_akpl_p6_question_traceability(
            [{"event_id": p6_syn["events"][0]["event_id"], "question": "resolve"}],
            p6_syn["events"],
        )
        if not trace["done_when_met"]:
            raise VerifierError(f"AKPL-P6 traceability audit failed: {trace}")

    # AKPL-P5 classifier checks (in-memory)
    fb_calls = 0

    def _mock_fallback(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal fb_calls
        fb_calls += 1
        return {"side": "candidate", "klass": "noise", "rule_id": "mock_cheap_model", "fallback_model": "mock-cheap"}

    cls_harness = classify_akpl_p5_failure(
        {"id": "syn-fail-1", "reason": "admission refused: missing grant"},
        fallback=_mock_fallback,
    )
    if cls_harness["side"] != "harness" or cls_harness["routing"]["route_target"] != "pipeline_inbox" or fb_calls != 0:
        raise VerifierError("AKPL-P5 harness classification or fallback gate failed")

    cls_cand = classify_akpl_p5_failure(
        {"id": "syn-res-1", "verdict": "FAIL_CORRECTNESS_TBO"},
        fallback=_mock_fallback,
    )
    if cls_cand["side"] != "candidate" or cls_cand["routing"]["route_target"] != "owner_session" or fb_calls != 0:
        raise VerifierError("AKPL-P5 candidate TBO classification failed")

    cls_unclassified = classify_akpl_p5_failure(
        {"id": "syn-unk-1", "verdict": "MYSTERY_TOKEN_XYZ"},
        fallback=_mock_fallback,
    )
    if not cls_unclassified["used_fallback"] or cls_unclassified["confidence"] != "FALLBACK" or fb_calls != 1:
        raise VerifierError("AKPL-P5 fallback invocation on UNCLASSIFIED failed")

    on_disk = audit_on_disk_akpl_artifacts(research_root=research_root, epyc_root=epyc_root)

    payload: dict[str, Any] = {
        "receipt_schema": "epyc.c26_campaign_receipt.v1",
        "verifier_version": SCHEMA_VERSION,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA_ID,
        "task_class": "non-inference",
        "live_llama_server_launched": False,
        "gpu_or_cpu_inference_executed": False,
        "gpu_touches": 0,
        "network_downloads_executed": False,
        "pushed": False,
        "handoff_sources": [
            "handoffs/active/churn-pipeline.md:87-101",
            "docs/design/autokernel-parallel-loop.md",
        ],
        "box_ids": [
            "KEEPER-GRANT-CAP",
            "AKPL-P1",
            "AKPL-P5",
            "AKPL-P6",
        ],
        "synthetic_checks": {
            "keeper_grant_cap": {
                "non_resumable_52h_publish_refused": not cap_52h_refused["admitted"],
                "non_resumable_52h_publish_reason_code": cap_52h_refused["reason_code"],
                "non_resumable_52h_keeper_capped_s": cap_52h_keeper["capped_window_s"],
                "margin_40000s_capped_s": cap_margin["capped_window_s"],
                "resumable_52h_admitted": cap_resumable["admitted"],
                "resumable_52h_uncapped": not cap_resumable["was_capped"],
            },
            "akpl_p1": {
                "pass_verdict": p1_pass["verdict"],
                "pass_gate_id": p1_pass["gate_id"],
                "fail_kld_verdict": p1_fail_kld["verdict"],
                "fail_kld_gate_id": p1_fail_kld["gate_id"],
                "noise_verdict": p1_noise["verdict"],
                "futility_harness_verdict": p1_fut_harness["verdict"],
                "futility_harness_gate_id": p1_fut_harness["gate_id"],
                "filed_roundtrip_verdict": filed_v["verdict"],
                "llm_turns": 0,
            },
            "akpl_p5": {
                "handback_positive_stamp": hb_ok["stamp"],
                "handback_prod_guard_stamp": hb_bad_prod["stamp"],
                "handback_prod_guard_rules": hb_bad_prod["failing_rule_ids"],
                "handback_empty_stamp": hb_empty["stamp"],
                "harness_fail_side": cls_harness["side"],
                "harness_route_target": cls_harness["routing"]["route_target"],
                "harness_consumes_main_turn": cls_harness["routing"]["consumes_main_thread_turn"],
                "candidate_tbo_side": cls_cand["side"],
                "candidate_tbo_klass": cls_cand["klass"],
                "fallback_used_only_on_unclassified": cls_unclassified["used_fallback"] and fb_calls == 1,
            },
            "akpl_p6": {
                "synthetic_total_events": p6_syn["total_events"],
                "synthetic_counts_by_trigger_class": p6_syn["counts_by_trigger_class"],
                "synthetic_excluded_promotion_count": p6_syn["excluded_promotion_count"],
                "synthetic_all_packages_valid": p6_syn["contract_audit"]["all_packages_valid"],
                "synthetic_traceability_done_when_met": trace["done_when_met"],
                "read_only": p6_syn["read_only"],
                "never_sends": p6_syn["never_sends"],
                "promotion_signing_excluded": p6_syn["promotion_signing_excluded"],
            },
            "all_synthetic_checks_passed": True,
        },
        "on_disk_audit": on_disk,
    }
    payload = sanitize_floats(payload, decimals=6)
    payload["hygiene"] = audit_json_hygiene(payload, max_decimals=6)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic + read-only on-disk audits")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--research-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--epyc-root", type=Path, default=EPYC_ROOT)
    args = parser.parse_args(argv)

    if not args.self_test:
        parser.error("specify --self-test")

    report = run_self_test(research_root=args.research_root, epyc_root=args.epyc_root)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if not report["hygiene"]["hygiene_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
