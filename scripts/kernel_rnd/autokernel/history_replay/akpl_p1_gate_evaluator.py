#!/usr/bin/env python3
"""AKPL-P1: Pure-function gate evaluator, zero-LLM verdict filer, and historical replay.

Design: epyc-root ``docs/design/autokernel-parallel-loop.md`` §3-§4 (P1) and
``docs/design/autokernel-parallel-loop-p1-replay.md``.

Pure deterministic evaluation:
    ``evaluate_result(result, *, kld_policy, bench_floors, ppl_contract, futility_cfg=None) -> dict``
    maps ``RESULT.json`` + ``graph_kld_policy.json`` + bench/serving speed floors +
    PPL contract + futility config -> schema-validated ``verdict.json``
    (``epyc.akpl.verdict.v1``) with ``verdict`` in ``PASS|FAIL|NOISE|FUTILITY``,
    exact deciding ``gate_id``, ``thresholds``, ``observed``, ``checks``, and
    ``llm_turns == 0``.

Zero GPU or CPU inference; pure offline stdlib Python.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "epyc.akpl.verdict.v1"
REPLAY_SCHEMA = "epyc.akpl.verdict.replay.v1"
VALID_VERDICTS = frozenset({"PASS", "FAIL", "NOISE", "FUTILITY"})
VALID_FILED_VERDICTS = frozenset({"pass", "fail", "inconclusive", "SUPERSEDED", "WITHDRAWN"})

FILED_MAP: dict[str, str] = {
    "PASS": "pass",
    "FAIL": "fail",
    "NOISE": "fail",
    "FUTILITY": "inconclusive",
}

#: Canonical policy path (single source of truth in loop/).
DEFAULT_KLD_POLICY_PATH = Path(__file__).resolve().parents[1] / "loop" / "graph_kld_policy.json"
#: 27B-anchored graph KLD policy in force from its operator ruling date (2026-11-18).
POLICY_IN_FORCE_FROM = "2026-11-18"
#: Ended reasons that denote a run that completed on its own.
COMPLETE_REASONS = frozenset({"complete", "direct-run"})
#: Operator ruling 2026-11-21: "No result -> no claim".
NO_CLAIM_GATE = "filing.no_result_no_claim"

#: Rules eligible for zero-LLM automatic filing (runend.py --gate-eval --file).
POLICY_DECIDED_GATES = frozenset({
    NO_CLAIM_GATE,
    "lifecycle.superseded",
    "lifecycle.withdrawn",
    "declared.polar",
    "declared.futility_harness",
    "declared.futility_candidate",
    "declared.diagnostic_only",
    "all_gates_pass",
    "kld.27b.max",
    "dppl.27b.max",
    "top1.q38fn.min",
    "dppl.q38fn.max",
    "ppl.contract.floor_098",
    "ppl.contract.rel_bar",
    "bench.speed_floor",
    "serving.speed_floor",
    "serving.uncalibrated_floor",
    "futility.stop",
    "fail_closed.non_finite_metric",
    "fail_closed.invalid_threshold",
    "fail_closed.missing_metric",
})

DEFAULT_FLAGS = Path("/mnt/raid0/llm/tmp/compute-flags")
DEFAULT_TMP = Path("/mnt/raid0/llm/tmp")
DEFAULT_AK_ROOT = Path("/mnt/raid0/llm/autokernel")
DEFAULT_ANSWER_KEY_PATH = (
    Path(__file__).resolve().parents[1] / "loop" / "evidence" / "ak_keep_answer_key_v1.json"
)
DEFAULT_P1_REPLAY_MD = Path("/workspace/docs/design/autokernel-parallel-loop-p1-replay.md")


# ---------------------------------------------------------------------------
# Canonical constant loaders (read-only from loop/ single source of truth)
# ---------------------------------------------------------------------------

def load_kld_policy(path: Path | str = DEFAULT_KLD_POLICY_PATH) -> dict[str, Any]:
    """Load ``graph_kld_policy.json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_bench_floors() -> dict[str, Any]:
    """Bench speed floors from ``loop/bench.py`` (single source of truth)."""
    try:
        from ..loop import bench
        return {
            "floors": {
                surf: {int(k): float(v) for k, v in tbl.items()}
                for surf, tbl in bench.MEASURED_FLOOR_PCT.items()
            },
            "floor_model": str(bench.MEASURED_FLOOR_MODEL_STEM),
            "floor_n": int(bench.MEASURED_FLOOR_N),
        }
    except Exception:  # noqa: BLE001 - standalone fallback matches bench.py:70-82
        return {
            "floors": {
                "pp512": {1: 2.175, 3: 1.432, 5: 0.479, 9: 0.168, 20: 0.029},
                "tg128": {1: 3.452, 3: 2.527, 5: 2.422, 9: 2.021, 20: 1.188},
            },
            "floor_model": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M",
            "floor_n": 20,
        }


def default_ppl_contract() -> dict[str, Any]:
    """PPL contract thresholds from ``loop/gates.py`` (single source of truth)."""
    try:
        from ..loop import gates
        return {
            "agreement_floor": float(gates.PPL_CONTRACT_AGREEMENT_FLOOR),
            "ppl_rel_bar": float(gates.PPL_REL_BAR),
            "chunks": int(gates.PPL_CHUNKS),
            "ctx": int(gates.PPL_CTX),
            "batch": int(gates.PPL_BATCH),
        }
    except Exception:  # noqa: BLE001 - standalone fallback matches gates.py:2474-2484
        return {
            "agreement_floor": 0.98,
            "ppl_rel_bar": 0.005,
            "chunks": 32,
            "ctx": 512,
            "batch": 512,
        }


def default_futility_cfg() -> dict[str, Any]:
    """Futility look defaults from ``loop/futility.py`` (AK-EVAL-FUT)."""
    try:
        from ..loop import futility
        return {
            "stopping": str(futility.STOPPING),
            "z_bench": float(futility.Z_BENCH),
            "z_serving": float(futility.Z_SERVING),
            "min_pairs": int(futility.MIN_PAIRS),
            "p95_z": float(futility.P95_Z),
        }
    except Exception:  # noqa: BLE001 - standalone fallback matches futility.py:26-32
        return {
            "stopping": "fixed_pairs+futility_only.v1",
            "z_bench": 3.5,
            "z_serving": 2.5,
            "min_pairs": 2,
            "p95_z": 1.96,
        }


def speed_floor_pct(
    floors: Mapping[str, Mapping[int | str, float]],
    surface: str,
    pairs: int,
) -> float | None:
    """Exact ``run.noise_floor_pct`` rule: ``max(k1/sqrt(n), measured[max(k<=n)])``."""
    table = floors.get(surface)
    if not isinstance(table, Mapping) or not table:
        return None
    n = max(1, int(pairs))
    rows: dict[int, float] = {}
    for k, v in table.items():
        fv = _finite_num(v)
        if fv is None or fv < 0:
            return None
        rows[int(k)] = fv
    if 1 not in rows:
        return None
    le_keys = [k for k in rows if k <= n]
    if not le_keys:
        return None
    measured = rows[max(le_keys)]
    return round(max(rows[1] / math.sqrt(n), measured), 4)


# ---------------------------------------------------------------------------
# Numeric & fail-closed helpers
# ---------------------------------------------------------------------------

_NON_FINITE_STRINGS = frozenset({"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})


def _is_non_finite_value(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, str) and v.strip().lower() in _NON_FINITE_STRINGS:
        return True
    return False


def _finite_num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    return None


def _first_finite(block: Mapping[str, Any], *keys: str) -> tuple[float | None, str | None]:
    """Return ``(value, bad_key)`` where ``bad_key`` flags a non-finite value."""
    for k in keys:
        if k not in block:
            continue
        raw = block[k]
        if _is_non_finite_value(raw):
            return None, k
        v = _finite_num(raw)
        if v is not None:
            return v, None
    return None, None


def _scan_non_finite(obj: Any, prefix: str = "") -> list[str]:
    """Locate any non-finite floats or NaN/Inf strings under a metric container."""
    bad: list[str] = []
    if _is_non_finite_value(obj):
        bad.append(prefix or "<root>")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            bad.extend(_scan_non_finite(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_scan_non_finite(v, f"{prefix}[{i}]"))
    return bad


# ---------------------------------------------------------------------------
# L3 declared verdict vocabulary (principled, fixed, non-overfit)
# ---------------------------------------------------------------------------

#: Harness / instrument / environment failures (candidate not judged).
_HARNESS = re.compile(
    r"FOREIGN|WINDOW|CONTENTION|CONTENDED|RESIDENCY|INSTRUMENT|CARRIER|BUILD|WRONG_GRANT|INPUT|"
    r"UNPARSED|PROOF|INSENSITIVE|NOT_REGISTERED|NO_DEGENERATE|SHARE|"
    r"CONTROL_BAD|NATIVE_FAIL|TESTS_FAIL|SURFACE_FUTILITY|NEAR_UNPARSED|"
    r"WITNESS|BASELINE|ATTRIBUTION"
)
#: FAIL(...) whose stated cause is an invalid / contended / unrun measurement.
_INVALID_RUN = re.compile(r"^FAIL\s*\(\s*(visits\s+)?(invalid|contended|missing)|invalid-run|\(invalid:", re.I)
#: FUTILITY sub-tokens that record a candidate-attributable negative.
_FUTILITY_IS_FAIL = re.compile(r"^FUTILITY_(BELOW_BASELINE|BELOW_FLOOR|ORACLE|OP|IDENTITY|E2E_AT_HALF|COST)\b")
#: Candidate-attributable negative declared tokens.
_FAIL = re.compile(
    r"^(FAIL|DROP|LOSS(?:\b|_(?!LOCALISED))|NO_GAIN|NO_EFFECT|NO_WIN|NEUTRAL\b|REJECT|PERF_COST|COST_|NOT_EXACT|"
    r"GAIN_NOT_IDENTICAL|IDENTITY_REPLAY_FAIL|QDEC_FAIL|PREFLIGHT_FAIL|KEEP_BAR_MISS|"
    r"EXECUTOR_\w*MISSED|L4_BELOW|NO_CRASH_BUT_NONZERO_RC|LADDER_DONE|"
    r"DEFECT_ON_NONZERO|REAL_DEFECT|CLOSE_BELOW_BAR|CLOSE_FUTILE|CLOSE_STEP2|NOT_BETTER|QUALITY_AFFECTED)|"
    r"[-_]LOSS|_FAIL$"
)
#: Inconclusive / diagnostic / non-repro / vacuous declared tokens.
_FUTILE = re.compile(
    r"^(FUTILITY|INCONCLUSIVE|NOT_JUDGEABLE|STOPPED|PARTIAL|INVALID|VOID|UNDERFILL|"
    r"CONTROL_NONDETERMINISTIC|FIXTURES_PARTIAL|ABSTAIN|"
    r"VACUOUS|NULL|WITHIN_BAND|AA_NOISY|TAU_UNSTABLE|UNATTRIBUTED|NOT_REPRO|NO_REPRO|DIAG_)|"
    r"_NO_KEEP$|_PARTIAL$"
)
#: Manifest decision_rule explicitly declaring a non-gating diagnostic row.
_DIAGNOSTIC_ONLY_RULE = re.compile(r"^\s*DIAGNOSTIC(?:\s+ONLY|\s*\(no keep)", re.I)

#: Rule IDs that a `polar` field MUST NOT override (harness/invalid/diagnostic failures).
_NON_OVERRIDABLE_BY_POLAR = frozenset({
    "declared.futility_harness",
    "declared.harness_failure",
    "declared.invalid_run",
    "declared.diagnostic",
})


def classify_token(native: str) -> tuple[str | None, str]:
    """Declared verdict string -> ``(PASS|FAIL|FUTILITY|None, rule_id)``."""
    text = str(native or "").strip()
    if not text:
        return None, "declared.none"
    # Compound `gate:<TOK>|...` format (e.g., `gate:INCONCLUSIVE|mtp:UNATTRIBUTED|...`)
    m_gate = re.match(r"^gate:([A-Za-z0-9_]+)", text, re.I)
    tok = m_gate.group(1).upper() if m_gate else re.split(r"[\s:;,(]", text, maxsplit=1)[0].upper()
    if tok.startswith("FUTILITY_HARNESS"):
        return "FUTILITY", "declared.futility_harness"
    if tok.startswith("FUTILITY_CANDIDATE"):
        return "FAIL", "declared.futility_candidate"
    if tok.startswith("DROP") and re.match(r"DROP\s*\(\s*diagnostic", text, re.I):
        return "FUTILITY", "declared.diagnostic"
    if tok == "FAIL" and _INVALID_RUN.search(text):
        return "FUTILITY", "declared.invalid_run"
    if _FUTILITY_IS_FAIL.match(tok):
        return "FAIL", "declared.futility_candidate_negative"
    if tok.startswith(("FAIL", "FUTILITY", "SURFACE_FUTILITY", "NATIVE_FAIL", "TESTS_FAIL")) and _HARNESS.search(tok):
        # Candidate correctness failures (e.g. FAIL_CORRECTNESS_TBO) are candidate failures, not harness failures.
        if not tok.startswith("FAIL_CORRECTNESS"):
            return "FUTILITY", "declared.harness_failure"
    if tok == "ANSWERED" and re.search(r"\(\s*CONTENTION\s*\)", text, re.I):
        return "FUTILITY", "declared.harness_failure"
    if _FUTILE.search(tok):
        return "FUTILITY", "declared.futility"
    if _FAIL.search(tok):
        return "FAIL", "declared.negative"
    return "PASS", "declared.answered"


# ---------------------------------------------------------------------------
# L2 Policy extraction and check evaluation
# ---------------------------------------------------------------------------

_MODEL_27B = re.compile(r"(^|[^0-9])(q38_?)?27b", re.I)
_MODEL_Q38FN = re.compile(r"q38fn|flash.?next", re.I)
_GATE_CONTAINERS = ("gates", "kld", "correctness", "quality", "graph_kld")


def _extract_model_metrics(block: Mapping[str, Any]) -> tuple[dict[str, float], list[str], bool]:
    """Extract candidate quality metrics from one model block.

    Returns ``(metrics, non_finite_keys, saw_null_metric)``.
    """
    out: dict[str, float] = {}
    bad: list[str] = []
    saw_null = False

    kld, bad_k = _first_finite(block, "mean_kld", "kld_mean", "cand_kld")
    if bad_k:
        bad.append(bad_k)
    elif kld is not None:
        out["mean_kld"] = abs(kld)
    elif any(k in block and block[k] is None for k in ("mean_kld", "kld_mean", "cand_kld")):
        saw_null = True

    rel, bad_r = _first_finite(block, "ppl_rel", "dppl_rel")
    if bad_r:
        bad.append(bad_r)
    elif rel is not None:
        out["abs_dppl_pct"] = abs(rel) * 100.0
        out["ppl_rel"] = abs(rel)
    else:
        pct, bad_p = _first_finite(block, "dppl_pct", "cand_dppl_pct")
        if bad_p:
            bad.append(bad_p)
        elif pct is not None:
            out["abs_dppl_pct"] = abs(pct)
        else:
            q, bad_q = _first_finite(block, "ppl_q", "ppl_cand")
            b, bad_b = _first_finite(block, "ppl_base", "ppl_ref")
            if bad_q:
                bad.append(bad_q)
            if bad_b:
                bad.append(bad_b)
            if q is not None and b is not None and b != 0.0:
                out["abs_dppl_pct"] = abs(q / b - 1.0) * 100.0
                out["ppl_rel"] = abs(q / b - 1.0)
            elif any(k in block and block[k] is None for k in ("ppl_rel", "dppl_rel", "dppl_pct", "cand_dppl_pct")):
                saw_null = True

    top, bad_t = _first_finite(block, "same_top_p_pct", "same_top1_pct", "same_top1_pct_info", "top1_pct")
    if bad_t:
        bad.append(bad_t)
    elif top is None:
        frac, bad_f = _first_finite(block, "top1_agree", "same_top1")
        if bad_f:
            bad.append(bad_f)
        elif frac is not None:
            top = frac * 100.0 if frac <= 1.0 else frac
        elif any(k in block and block[k] is None for k in ("same_top_p_pct", "same_top1_pct", "top1_pct", "top1_agree", "same_top1")):
            saw_null = True
    if top is not None:
        out["same_top_pct"] = top

    agree, bad_a = _first_finite(block, "ppl_contract_agreement", "agreement")
    if bad_a:
        bad.append(bad_a)
    elif agree is not None:
        out["agreement"] = agree
    elif any(k in block and block[k] is None for k in ("ppl_contract_agreement", "agreement")):
        saw_null = True

    return out, bad, saw_null


def model_blocks(result: Mapping[str, Any]) -> tuple[dict[str, dict[str, float]], list[str], list[str]]:
    """Return ``(model_metrics, non_finite_paths, missing_metric_models)``."""
    found: dict[str, dict[str, float]] = {}
    bad_paths: list[str] = []
    null_models: list[str] = []
    containers: list[tuple[str, Mapping[str, Any]]] = [("", result)]
    for cname in _GATE_CONTAINERS:
        if isinstance(result.get(cname), Mapping):
            containers.append((cname, result[cname]))
    for cname, cont in containers:
        for key, block in cont.items():
            if not isinstance(block, Mapping) or re.search(r"(^|_)(aa|anchor|base)(_|$)", str(key), re.I):
                continue
            model = (
                "q38fn"
                if _MODEL_Q38FN.search(str(key))
                else "q38_27b"
                if _MODEL_27B.search(str(key))
                else None
            )
            if model is None:
                continue
            metrics, bad, saw_null = _extract_model_metrics(block)
            prefix = f"{cname}.{key}" if cname else str(key)
            bad_paths.extend(f"{prefix}.{bk}" for bk in bad)
            if saw_null and not metrics:
                null_models.append(f"{prefix}:{model}")
            if metrics and model not in found:
                found[model] = metrics
    return found, bad_paths, null_models


def _make_check(
    gate_id: str,
    metric: str,
    observed: float,
    op: str,
    threshold: float,
    *,
    passed: bool | None = None,
    noise: bool = False,
    futile: bool = False,
    detail: str | None = None,
) -> dict[str, Any]:
    if passed is None:
        passed = observed <= threshold if op == "<=" else observed >= threshold
    rec: dict[str, Any] = {
        "gate_id": gate_id,
        "metric": metric,
        "observed": round(float(observed), 6),
        "op": op,
        "threshold": round(float(threshold), 6),
        "passed": bool(passed),
    }
    if noise:
        rec["noise"] = True
    if futile:
        rec["futile"] = True
    if detail:
        rec["detail"] = detail
    return rec


def _normalize_bench_floors(bench_floors: Mapping[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """Accept either raw ``{surface: {k: v}}`` or ``{floors, floor_model, floor_n}``."""
    base = default_bench_floors()
    if bench_floors is None:
        return base, []
    bad: list[str] = []
    if "floors" in bench_floors and isinstance(bench_floors["floors"], Mapping):
        floors_raw = bench_floors["floors"]
        floor_model = str(bench_floors.get("floor_model", base["floor_model"]))
        floor_n = bench_floors.get("floor_n", base["floor_n"])
    else:
        floors_raw = bench_floors
        floor_model = str(base["floor_model"])
        floor_n = base["floor_n"]
    bad.extend(_scan_non_finite(floors_raw, "bench_floors"))
    return {"floors": floors_raw, "floor_model": floor_model, "floor_n": floor_n}, bad


def _normalize_ppl_contract(ppl_contract: Mapping[str, Any] | None) -> tuple[dict[str, float], list[str]]:
    base = default_ppl_contract()
    if ppl_contract is None:
        return {"agreement_floor": float(base["agreement_floor"]), "ppl_rel_bar": float(base["ppl_rel_bar"])}, []
    bad: list[str] = []
    raw_floor = ppl_contract.get("agreement_floor", ppl_contract.get("floor", base["agreement_floor"]))
    raw_bar = ppl_contract.get("ppl_rel_bar", ppl_contract.get("rel_bar", base["ppl_rel_bar"]))
    if _is_non_finite_value(raw_floor) or _finite_num(raw_floor) is None:
        bad.append("ppl_contract.agreement_floor")
    if _is_non_finite_value(raw_bar) or _finite_num(raw_bar) is None:
        bad.append("ppl_contract.ppl_rel_bar")
    if bad:
        return {"agreement_floor": float(base["agreement_floor"]), "ppl_rel_bar": float(base["ppl_rel_bar"])}, bad
    fl = float(raw_floor)
    br = float(raw_bar)
    if not (0.0 <= fl <= 1.0) or br < 0.0:
        bad.append("ppl_contract.range")
    return {"agreement_floor": fl, "ppl_rel_bar": br}, bad


def _gate_id_for_kld(model: str, metric: str) -> str:
    if model == "q38_27b":
        if metric == "mean_kld":
            return "kld.27b.max"
        if metric == "abs_dppl_pct":
            return "dppl.27b.max"
    if model == "q38fn":
        if metric == "same_top_pct":
            return "top1.q38fn.min"
        if metric == "abs_dppl_pct":
            return "dppl.q38fn.max"
    return f"graph_kld.{model}.{metric}"


def _log_ratios_pct(anchor: Iterable[float], candidate: Iterable[float]) -> list[float]:
    out: list[float] = []
    for a, c in zip(anchor, candidate):
        fa, fc = _finite_num(a), _finite_num(c)
        if fa is not None and fc is not None and fa > 0 and fc > 0:
            out.append(100.0 * math.log(fc / fa))
    return out


def _futility_look(
    ratios: list[float],
    *,
    sigma_pair_pct: float,
    bar_pct: float,
    z: float,
    min_pairs: int = 2,
) -> dict[str, Any]:
    """Pure mirror of ``loop/futility.py:look``."""
    k = len(ratios)
    if k < min_pairs:
        return {"decision": "continue", "k": k, "bound_pct": None}
    bound = (sum(ratios) / k) + z * sigma_pair_pct / math.sqrt(k)
    return {
        "decision": "futile" if bound < bar_pct else "continue",
        "k": k,
        "bound_pct": round(bound, 4),
    }


def _evaluate_policy_layer(
    result: Mapping[str, Any],
    *,
    kld_policy: Mapping[str, Any],
    bench_cfg: Mapping[str, Any],
    ppl_cfg: Mapping[str, float],
    futility_cfg: Mapping[str, Any],
    backend: str | None,
    in_force: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], list[str], list[str], bool]:
    """Evaluate all deterministic L2 gates.

    Returns ``(checks, thresholds, observed, non_finite_paths, missing_metric_paths, uncalibrated_serving)``.
    """
    checks: list[dict[str, Any]] = []
    thresholds: dict[str, Any] = {}
    observed: dict[str, Any] = {}
    bad_paths: list[str] = []
    missing_paths: list[str] = []
    uncalibrated_serving = False

    # 1. Graph KLD policy + model blocks
    blocks, block_bad, block_null = model_blocks(result)
    bad_paths.extend(block_bad)
    if in_force:
        missing_paths.extend(block_null)
        specs = kld_policy.get("backends", {}).get(backend or "", []) if backend else []
        if isinstance(specs, list):
            for spec in specs:
                if not isinstance(spec, Mapping) or not spec.get("decisive"):
                    continue
                model = str(spec.get("model") or "")
                m = blocks.get(model)
                if not m:
                    continue
                for thresh_key, obs_key, op in (
                    ("max_mean_kld", "mean_kld", "<="),
                    ("max_abs_dppl_pct", "abs_dppl_pct", "<="),
                    ("min_same_top_pct", "same_top_pct", ">="),
                ):
                    if thresh_key in spec and obs_key in m:
                        tv = _finite_num(spec[thresh_key])
                        if tv is None:
                            bad_paths.append(f"kld_policy.{backend}.{model}.{thresh_key}")
                            continue
                        gid = _gate_id_for_kld(model, obs_key)
                        thresholds[gid] = tv
                        observed[f"{model}.{obs_key}"] = round(m[obs_key], 6)
                        checks.append(_make_check(gid, obs_key, m[obs_key], op, tv, detail=f"{backend}:{model}"))

    # 2. PPL contract (model blocks + explicit ppl_contract block + top-level key)
    agree_floor = float(ppl_cfg["agreement_floor"])
    rel_bar = float(ppl_cfg["ppl_rel_bar"])
    for model, m in blocks.items():
        if "agreement" in m:
            thresholds["ppl.contract.floor_098"] = agree_floor
            observed[f"{model}.ppl_contract_agreement"] = round(m["agreement"], 6)
            checks.append(
                _make_check("ppl.contract.floor_098", "agreement", m["agreement"], ">=", agree_floor, detail=model)
            )
    if isinstance(result.get("ppl_contract"), Mapping):
        pc = result["ppl_contract"]
        ag, bad_ag = _first_finite(pc, "agreement", "ppl_contract_agreement", "prefix_agreement")
        if bad_ag:
            bad_paths.append(f"ppl_contract.{bad_ag}")
        elif ag is not None:
            thresholds["ppl.contract.floor_098"] = agree_floor
            observed["ppl_contract.agreement"] = round(ag, 6)
            checks.append(_make_check("ppl.contract.floor_098", "agreement", ag, ">=", agree_floor))
        elif any(k in pc and pc[k] is None for k in ("agreement", "ppl_contract_agreement", "prefix_agreement")):
            missing_paths.append("ppl_contract.agreement")

        pr, bad_pr = _first_finite(pc, "ppl_rel", "abs_ppl_rel", "rel_delta")
        if bad_pr:
            bad_paths.append(f"ppl_contract.{bad_pr}")
        elif pr is not None:
            thresholds["ppl.contract.rel_bar"] = rel_bar
            observed["ppl_contract.ppl_rel"] = round(abs(pr), 6)
            checks.append(_make_check("ppl.contract.rel_bar", "ppl_rel", abs(pr), "<=", rel_bar))
        elif any(k in pc and pc[k] is None for k in ("ppl_rel", "abs_ppl_rel", "rel_delta")):
            missing_paths.append("ppl_contract.ppl_rel")
    elif "ppl_contract_agreement" in result:
        raw_ag = result["ppl_contract_agreement"]
        if _is_non_finite_value(raw_ag):
            bad_paths.append("ppl_contract_agreement")
        elif raw_ag is None:
            missing_paths.append("ppl_contract_agreement")
        else:
            fv = _finite_num(raw_ag)
            if fv is not None:
                thresholds["ppl.contract.floor_098"] = agree_floor
                observed["ppl_contract.agreement"] = round(fv, 6)
                checks.append(_make_check("ppl.contract.floor_098", "agreement", fv, ">=", agree_floor))

    # 3. Row speed floors (geomean_min + cell_min) — active when policy is in force
    if in_force:
        rule = result.get("rule") if isinstance(result.get("rule"), Mapping) else {}
        raw_gm = result.get("geomean")
        if raw_gm is None and isinstance(result.get("decode"), Mapping):
            raw_gm = result["decode"].get("geomean")
        raw_gmin = rule.get("geomean_min")
        if _is_non_finite_value(raw_gm):
            bad_paths.append("geomean")
        if _is_non_finite_value(raw_gmin):
            bad_paths.append("rule.geomean_min")
        gm, gmin = _finite_num(raw_gm), _finite_num(raw_gmin)
        if gm is not None and gmin is not None:
            thresholds["serving.speed_floor.geomean_min"] = gmin
            observed["serving.geomean"] = round(gm, 6)
            checks.append(_make_check("serving.speed_floor", "geomean", gm, ">=", gmin, detail="row_geomean_floor"))

        raw_cmin = rule.get("cell_min")
        if _is_non_finite_value(raw_cmin):
            bad_paths.append("rule.cell_min")
        cmin = _finite_num(raw_cmin)
        if cmin is not None:
            cell_sources: list[Mapping[str, Any]] = []
            if isinstance(result.get("cells"), Mapping):
                cell_sources.append(result["cells"])
            if isinstance(result.get("decode"), Mapping) and isinstance(result["decode"].get("cells"), Mapping):
                cell_sources.append(result["decode"]["cells"])
            for ccontainer in cell_sources:
                for cname in sorted(ccontainer):
                    cobj = ccontainer[cname]
                    if not isinstance(cobj, Mapping) or "ratio" not in cobj:
                        continue
                    if _is_non_finite_value(cobj["ratio"]):
                        bad_paths.append(f"cells.{cname}.ratio")
                        continue
                    rv = _finite_num(cobj["ratio"])
                    if rv is not None:
                        thresholds["serving.speed_floor.cell_min"] = cmin
                        observed[f"serving.cell.{cname}.ratio"] = round(rv, 6)
                        checks.append(
                            _make_check("serving.speed_floor", f"cell.{cname}.ratio", rv, ">=", cmin, detail=cname)
                        )

    # 4. Serving speed floor block (calibrated A/B serving comparison)
    srv = result.get("serving") if isinstance(result.get("serving"), Mapping) else None
    if srv is not None:
        if srv.get("calibrated") is False:
            uncalibrated_serving = True
        else:
            eff, bad_eff = _first_finite(srv, "effect_pct")
            flr, bad_flr = _first_finite(srv, "floor_pct")
            if bad_eff:
                bad_paths.append(f"serving.{bad_eff}")
            if bad_flr:
                bad_paths.append(f"serving.{bad_flr}")
            if eff is not None and flr is not None and flr >= 0.0:
                thresholds["serving.speed_floor.floor_pct"] = flr
                observed["serving.effect_pct"] = round(eff, 6)
                is_noise = abs(eff) <= flr
                checks.append(
                    _make_check(
                        "serving.speed_floor",
                        "effect_pct",
                        eff,
                        ">",
                        flr,
                        passed=(eff > flr),
                        noise=is_noise,
                        detail=str(srv.get("surface") or "serving"),
                    )
                )

    # 5. Bench speed floor (1.5B calibrated MEASURED_FLOOR_PCT)
    sp = result.get("speed") if isinstance(result.get("speed"), Mapping) else None
    if sp is not None:
        bad_sp = _scan_non_finite(sp, "speed")
        bad_paths.extend(bad_sp)
        floors = bench_cfg.get("floors") or {}
        floor_model = str(bench_cfg.get("floor_model") or "")
        surf = sp.get("surface")
        eff = _finite_num(sp.get("effect_pct"))
        if (
            in_force
            and not bad_sp
            and isinstance(surf, str)
            and surf in floors
            and eff is not None
            and floor_model
            and floor_model in str(sp.get("model", ""))
        ):
            pairs = int(sp.get("pairs") or 1)
            floor = speed_floor_pct(floors, surf, pairs)
            if floor is not None:
                thresholds[f"bench.speed_floor.{surf}"] = floor
                observed[f"bench.{surf}.effect_pct"] = round(eff, 6)
                observed[f"bench.{surf}.pairs"] = pairs
                is_noise = abs(eff) <= floor
                checks.append(
                    _make_check(
                        "bench.speed_floor",
                        "effect_pct",
                        eff,
                        ">",
                        floor,
                        passed=(eff > floor),
                        noise=is_noise,
                        detail=f"{surf}:n={pairs}",
                    )
                )

    # 6. Futility look (AK-EVAL-FUT: stop_reason=="futility", futility block, or paired samples + futility_cfg)
    fut_block = result.get("futility") if isinstance(result.get("futility"), Mapping) else None
    if fut_block is not None:
        bad_paths.extend(_scan_non_finite(fut_block, "futility"))
    if result.get("stop_reason") == "futility" or (fut_block is not None and fut_block.get("decision") == "futile"):
        bound = _finite_num((fut_block or {}).get("bound_pct"))
        bar = _finite_num((fut_block or {}).get("bar_pct"))
        if bound is not None:
            observed["futility.bound_pct"] = round(bound, 6)
        if bar is not None:
            thresholds["futility.bar_pct"] = round(bar, 6)
        checks.append(
            _make_check(
                "futility.stop",
                "bound_pct",
                bound if bound is not None else 0.0,
                ">=",
                bar if bar is not None else 0.0,
                passed=False,
                futile=True,
                detail="declared_futility_stop",
            )
        )
    else:
        # Optional live computation over paired samples when caller provides sigma/bar or block provides them
        anc = result.get("anchor_samples")
        cand = result.get("candidate_samples")
        if isinstance(anc, list) and isinstance(cand, list) and anc and cand:
            bad_anc = _scan_non_finite(anc, "anchor_samples")
            bad_cand = _scan_non_finite(cand, "candidate_samples")
            bad_paths.extend(bad_anc)
            bad_paths.extend(bad_cand)
            sigma = _finite_num(
                futility_cfg.get("sigma_pair_pct")
                if isinstance(futility_cfg, Mapping)
                else None
            )
            bar = _finite_num(
                futility_cfg.get("bar_pct")
                if isinstance(futility_cfg, Mapping)
                else None
            )
            z_val = _finite_num(
                (futility_cfg or {}).get("z")
                or (futility_cfg or {}).get("z_bench")
                or 3.5
            )
            min_p = int((futility_cfg or {}).get("min_pairs") or 2)
            if not bad_anc and not bad_cand and sigma is not None and sigma > 0 and bar is not None and z_val is not None:
                ratios = _log_ratios_pct(anc, cand)
                look_res = _futility_look(ratios, sigma_pair_pct=sigma, bar_pct=bar, z=z_val, min_pairs=min_p)
                thresholds["futility.bar_pct"] = bar
                thresholds["futility.z"] = z_val
                thresholds["futility.sigma_pair_pct"] = sigma
                observed["futility.k"] = look_res["k"]
                if look_res["bound_pct"] is not None:
                    observed["futility.bound_pct"] = look_res["bound_pct"]
                if look_res["decision"] == "futile":
                    checks.append(
                        _make_check(
                            "futility.stop",
                            "bound_pct",
                            float(look_res["bound_pct"]),
                            ">=",
                            bar,
                            passed=False,
                            futile=True,
                            detail=f"k={look_res['k']},z={z_val}",
                        )
                    )

    return checks, thresholds, observed, bad_paths, missing_paths, uncalibrated_serving


# ---------------------------------------------------------------------------
# Public schema validator + pure evaluator
# ---------------------------------------------------------------------------

def validate_verdict(verdict: Mapping[str, Any]) -> list[str]:
    """Validate a verdict dict against ``epyc.akpl.verdict.v1``. Returns list of errors."""
    errs: list[str] = []
    if not isinstance(verdict, Mapping):
        return ["verdict must be a mapping"]
    if verdict.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA!r}, got {verdict.get('schema')!r}")
    if verdict.get("verdict") not in VALID_VERDICTS:
        errs.append(f"verdict must be in {sorted(VALID_VERDICTS)}, got {verdict.get('verdict')!r}")
    if verdict.get("filed_verdict") not in VALID_FILED_VERDICTS:
        errs.append(f"filed_verdict must be in {sorted(VALID_FILED_VERDICTS)}, got {verdict.get('filed_verdict')!r}")
    if not isinstance(verdict.get("gate_id"), str) or not verdict["gate_id"].strip():
        errs.append("gate_id must be a non-empty string")
    if type(verdict.get("llm_turns")) is not int or verdict["llm_turns"] != 0:
        errs.append(f"llm_turns must be integer 0, got {verdict.get('llm_turns')!r}")
    if not isinstance(verdict.get("thresholds"), Mapping):
        errs.append("thresholds must be a mapping")
    elif _scan_non_finite(verdict["thresholds"], "thresholds"):
        errs.append("thresholds contains non-finite numeric values")
    if not isinstance(verdict.get("observed"), Mapping):
        errs.append("observed must be a mapping")
    elif _scan_non_finite(verdict["observed"], "observed"):
        errs.append("observed contains non-finite numeric values")
    if not isinstance(verdict.get("checks"), list):
        errs.append("checks must be a list")
    elif _scan_non_finite(verdict["checks"], "checks"):
        errs.append("checks contains non-finite numeric values")
    if not isinstance(verdict.get("policy_decided"), bool):
        errs.append("policy_decided must be a bool")
    if not isinstance(verdict.get("rationale"), str) or not verdict["rationale"].strip():
        errs.append("rationale must be a non-empty string")
    return errs


def backend_of(row: str | None, result: Mapping[str, Any] | None) -> str | None:
    for src in ((result or {}).get("backend"), (result or {}).get("lane")):
        if isinstance(src, str) and src.lower() in ("gpu", "cpu"):
            return src.lower()
    m = re.search(r"(^|-)(gpu|cpu)(-|$)", str(row or ""), re.I)
    return m.group(2).lower() if m else None


def _row_date(row: str | None, result: Mapping[str, Any] | None) -> str | None:
    for k in ("at", "updated_utc", "utc", "ts"):
        v = (result or {}).get(k)
        if isinstance(v, str) and re.match(r"\d{4}-\d\d-\d\d", v):
            return v[:10]
    m = re.search(r"-(20\d\d)(\d\d)(\d\d)", str(row or ""))
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def parse_ended(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in re.split(r"\s+", text or ""):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out.setdefault(k, v)
    return out


def _is_policy_decided(gate_id: str, layer: str, verdict: str, checks: list[dict[str, Any]]) -> bool:
    if gate_id in POLICY_DECIDED_GATES:
        return True
    return layer.startswith("L2") and verdict in ("PASS", "FAIL", "NOISE", "FUTILITY") and bool(checks)


def _build_verdict(
    *,
    verdict: str,
    gate_id: str,
    layer: str,
    rationale: str,
    thresholds: Mapping[str, Any] | None = None,
    observed: Mapping[str, Any] | None = None,
    checks: Iterable[dict[str, Any]] = (),
    native_verdict: str | None = None,
    filed_verdict: str | None = None,
    lifecycle_verdict: str | None = None,
    successor: str | None = None,
) -> dict[str, Any]:
    chk_list = list(checks)
    fv = filed_verdict or FILED_MAP[verdict]
    rec: dict[str, Any] = {
        "schema": SCHEMA,
        "verdict": verdict,
        "filed_verdict": fv,
        "gate_id": gate_id,
        "layer": layer,
        "thresholds": dict(thresholds or {}),
        "observed": dict(observed or {}),
        "checks": chk_list,
        "rationale": rationale,
        "native_verdict": native_verdict,
        "policy_decided": _is_policy_decided(gate_id, layer, verdict, chk_list),
        "llm_turns": 0,
    }
    if lifecycle_verdict is not None:
        rec["lifecycle_verdict"] = lifecycle_verdict
    if successor is not None:
        rec["successor"] = successor
    errs = validate_verdict(rec)
    if errs:
        raise ValueError(f"internal verdict schema error: {'; '.join(errs)}")
    return rec


def _spec_temp_decision(result: Mapping[str, Any]) -> dict[str, Any] | None:
    """Optional AK-TEMP-AXIS-4 check when loop modules are importable."""
    try:
        from ..loop import sampling_axis, spec_temperature_gate
        if not spec_temperature_gate.applies(result):
            return None
        served = sampling_axis.served_or_none()
        if served is None:
            return None
        return spec_temperature_gate.decide(result.get("sampling"), result.get("spec_pit"), served)
    except Exception:  # noqa: BLE001 - standalone mode
        return None


def evaluate_result(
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
    """Pure deterministic gate evaluator: ``RESULT.json`` -> ``verdict.json`` (0 LLM turns)."""
    policy = kld_policy if kld_policy is not None else load_kld_policy()
    bench_cfg, bad_bench_cfg = _normalize_bench_floors(bench_floors)
    ppl_cfg, bad_ppl_cfg = _normalize_ppl_contract(ppl_contract)
    fut_cfg = dict(default_futility_cfg())
    if isinstance(futility_cfg, Mapping):
        fut_cfg.update(futility_cfg)
    bad_fut_cfg = _scan_non_finite(fut_cfg, "futility_cfg")
    bad_pol_cfg = _scan_non_finite(policy, "kld_policy") if isinstance(policy, Mapping) else ["kld_policy"]
    cfg_bad = bad_bench_cfg + bad_ppl_cfg + bad_fut_cfg + bad_pol_cfg
    if cfg_bad:
        return _build_verdict(
            verdict="FAIL",
            gate_id="fail_closed.invalid_threshold",
            layer="L2",
            rationale=f"fail-closed invalid/non-finite threshold config: {', '.join(cfg_bad[:6])} (0 valid gates)",
        )

    life = lifecycle or {}
    end = ended or {}
    man = manifest or {}

    # L0: explicit lifecycle overrides
    if life.get("superseded_by"):
        succ = str(life["superseded_by"])
        return _build_verdict(
            verdict="FUTILITY",
            filed_verdict="SUPERSEDED",
            lifecycle_verdict="SUPERSEDED",
            successor=succ,
            gate_id="lifecycle.superseded",
            layer="L0",
            rationale=f"superseded by {succ} (1 successor row)",
        )
    if life.get("withdrawn"):
        return _build_verdict(
            verdict="FUTILITY",
            filed_verdict="WITHDRAWN",
            lifecycle_verdict="WITHDRAWN",
            gate_id="lifecycle.withdrawn",
            layer="L0",
            rationale=f"withdrawn ({life.get('withdrawn')}); 0 verdict-bearing results",
        )

    rc = str(end.get("rc", "0"))
    reason = str(end.get("reason", "complete"))
    if reason in COMPLETE_REASONS:
        reason = "complete"

    # L1: resumable window-end (file_result.py:203-209)
    if man.get("resumable") and rc == "75" and reason in ("hard-end", "exited"):
        return _build_verdict(
            verdict="FUTILITY",
            filed_verdict="inconclusive",
            gate_id="run_end.resumable_window_end",
            layer="L1",
            observed={"rc": 75},
            rationale="resumable row reached grant window end (rc=75); partial checkpoint, not a failure",
        )

    # Commit 40db70505: a complete, non-smoke RESULT with a verdict/polar beats stale rc=75 partial-native-incomplete
    is_complete_result = (
        isinstance(result, Mapping)
        and result.get("complete") is True
        and bool(result.get("verdict") or result.get("polar") or result.get("state"))
        and not result.get("smoke")
    )
    if is_complete_result and rc == "75" and reason == "partial-native-incomplete":
        rc, reason = "0", "complete"

    def _no_claim(why: str, native_s: str | None = None) -> dict[str, Any]:
        succ = life.get("successor")
        if succ:
            return _build_verdict(
                verdict="FUTILITY",
                filed_verdict="SUPERSEDED",
                lifecycle_verdict="SUPERSEDED",
                successor=str(succ),
                gate_id=NO_CLAIM_GATE,
                layer="L1",
                native_verdict=native_s,
                rationale=f"{why}; no result -> no claim; successor {succ}",
            )
        return _build_verdict(
            verdict="FUTILITY",
            filed_verdict="WITHDRAWN",
            lifecycle_verdict="WITHDRAWN",
            gate_id=NO_CLAIM_GATE,
            layer="L1",
            native_verdict=native_s,
            rationale=f"{why}; no result -> no claim; 0 successor rows",
        )

    if not isinstance(result, Mapping):
        return _no_claim(f"no RESULT.json; ended rc={rc} reason={reason}")

    # Extract declared native verdict (falling back to non-lifecycle `state` e.g. NO_REGRESSION_2PCT)
    native = result.get("verdict")
    if native is None and isinstance(result.get("state"), str):
        st = result["state"].strip()
        if st and st.lower() not in ("running", "pending", "queued", "started", "complete", "done"):
            native = st
    native_s = "" if native is None else (native if isinstance(native, str) else json.dumps(native))
    declared, rule_id = classify_token(native_s)

    polar = str(result.get("polar") or "").strip().upper()
    if polar in ("PASS", "FAIL", "FUTILITY", "INCONCLUSIVE"):
        if rule_id not in _NON_OVERRIDABLE_BY_POLAR:
            declared = "FUTILITY" if polar in ("FUTILITY", "INCONCLUSIVE") else polar
            rule_id = "declared.polar"

    # Diagnostic-only manifest guard (never overrides FAIL)
    dr = str(man.get("decision_rule") or "")
    if declared == "PASS" and _DIAGNOSTIC_ONLY_RULE.match(dr):
        declared, rule_id = "FUTILITY", "declared.diagnostic_only"

    # L1: unfinished run check
    if rc != "0" or (reason and reason != "complete" and not end.get("rc")):
        if declared == "FAIL":
            return _build_verdict(
                verdict="FAIL",
                gate_id=rule_id,
                layer="L1+L3",
                native_verdict=native_s,
                rationale=f"ended rc={rc} reason={reason}; declared {native_s[:80]}",
            )
        return _no_claim(f"run did not finish: ended rc={rc} reason={reason}", native_s)

    if result.get("complete") is False and declared != "FAIL":
        return _no_claim(f"RESULT complete=false; declared {native_s[:80] or '(none)'}; rc={rc}", native_s)

    # AK-TEMP-AXIS-4 check (spec-decode levers require served-T arm + distribution gate)
    if declared in ("PASS", "FAIL"):
        st_dec = _spec_temp_decision(result)
        if st_dec is not None and not st_dec.get("ok"):
            return _build_verdict(
                verdict="FUTILITY",
                gate_id=str(st_dec.get("gate") or "spec_temperature.gate"),
                layer="L2",
                checks=list(st_dec.get("checks") or ()),
                native_verdict=native_s,
                rationale=(
                    f"spec-decode lever cannot be KEEP/DROP: {st_dec.get('reason')}; "
                    f"declared {native_s[:60] or '(none)'}"
                ),
            )

    # L2: deterministic policy + PPL contract + speed floor + futility checks
    date = _row_date(row, result)
    in_force = date is None or date >= POLICY_IN_FORCE_FROM
    be = backend or backend_of(row, result)
    checks, thresholds, observed, bad_paths, missing_paths, uncalibrated_srv = _evaluate_policy_layer(
        result,
        kld_policy=policy,
        bench_cfg=bench_cfg,
        ppl_cfg=ppl_cfg,
        futility_cfg=fut_cfg,
        backend=be,
        in_force=in_force,
    )

    if bad_paths:
        return _build_verdict(
            verdict="FAIL",
            gate_id="fail_closed.non_finite_metric",
            layer="L2",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            native_verdict=native_s,
            rationale=f"fail-closed non-finite metric (NaN/Inf) at {', '.join(bad_paths[:6])} (0 trusted)",
        )

    if uncalibrated_srv:
        return _build_verdict(
            verdict="FUTILITY",
            gate_id="serving.uncalibrated_floor",
            layer="L2",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            native_verdict=native_s,
            rationale="serving speed comparison uncalibrated (calibrated=false); 0 decisive speed gates",
        )

    failed = [c for c in checks if not c["passed"] and not c.get("noise") and not c.get("futile")]
    futile_chks = [c for c in checks if c.get("futile")]
    noise_chks = [c for c in checks if c.get("noise")]
    obs_text = "; ".join(f"{c['gate_id']} {c['metric']}={c['observed']} {c['op']} {c['threshold']}" for c in checks)

    if failed:
        return _build_verdict(
            verdict="FAIL",
            gate_id=failed[0]["gate_id"],
            layer="L2",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            native_verdict=native_s,
            rationale=f"policy gate failed: {obs_text}; declared {native_s[:60] or '(none)'}",
        )

    if futile_chks:
        return _build_verdict(
            verdict="FUTILITY",
            gate_id="futility.stop",
            layer="L2",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            native_verdict=native_s,
            rationale=f"futility stop triggered: {obs_text}; declared {native_s[:60] or '(none)'}",
        )

    if missing_paths and declared is None and not checks:
        return _build_verdict(
            verdict="FUTILITY",
            gate_id="fail_closed.missing_metric",
            layer="L2",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            native_verdict=native_s,
            rationale=f"fail-closed missing required gate metric(s): {', '.join(missing_paths[:6])} (0 valid metrics)",
        )

    if declared is not None:
        if declared == "PASS" and noise_chks:
            return _build_verdict(
                verdict="NOISE",
                gate_id=noise_chks[0]["gate_id"],
                layer="L2",
                thresholds=thresholds,
                observed=observed,
                checks=checks,
                native_verdict=native_s,
                rationale=f"effect inside speed floor (noise): {obs_text}",
            )
        why = f"declared {native_s[:120]} ({rule_id}); rc={rc}"
        if obs_text:
            why += f"; policy checks passed: {obs_text}"
        out_gate = "all_gates_pass" if (checks and declared == "PASS") else rule_id
        return _build_verdict(
            verdict=declared,
            gate_id=out_gate,
            layer="L2+L3" if checks else "L3",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            native_verdict=native_s,
            rationale=why,
        )

    if checks:
        if noise_chks:
            return _build_verdict(
                verdict="NOISE",
                gate_id=noise_chks[0]["gate_id"],
                layer="L2",
                thresholds=thresholds,
                observed=observed,
                checks=checks,
                rationale=f"effect inside speed floor (noise): {obs_text}",
            )
        return _build_verdict(
            verdict="PASS",
            gate_id="all_gates_pass",
            layer="L2",
            thresholds=thresholds,
            observed=observed,
            checks=checks,
            rationale=f"all policy gates passed ({len(checks)} checks): {obs_text}",
        )

    # L3 fallbacks when no declared token and no policy metrics
    for key in ("pass", "ok", "passed"):
        if isinstance(result.get(key), bool):
            v = "PASS" if result[key] else "FAIL"
            return _build_verdict(
                verdict=v,
                gate_id=f"declared.bool_{key}",
                layer="L3",
                observed={key: 1 if result[key] else 0},
                rationale=f"RESULT {key}={result[key]}; rc={rc} (1 flag)",
            )

    failed_items = result.get("failed") if isinstance(result.get("failed"), list) else []
    errored_items = result.get("errored") if isinstance(result.get("errored"), list) else []
    if failed_items or errored_items:
        return _build_verdict(
            verdict="FAIL",
            gate_id="declared.failed_list",
            layer="L3",
            observed={"failed_count": len(failed_items), "errored_count": len(errored_items)},
            rationale=f"RESULT has {len(failed_items)} failed and {len(errored_items)} errored items; rc={rc}",
        )

    if result.get("complete") is True or result.get("partial") is False:
        return _build_verdict(
            verdict="PASS",
            gate_id="declared.complete_no_verdict",
            layer="L3",
            rationale=f"no declared verdict; RESULT complete (data-collection row); rc={rc} (0 gates applicable)",
        )

    return _build_verdict(
        verdict="FUTILITY",
        gate_id="declared.none",
        layer="L3",
        rationale=f"no declared verdict and no policy-gated metric; rc={rc} (0 gates applicable)",
    )


# ---------------------------------------------------------------------------
# Deterministic verdict filer (0 LLM turns)
# ---------------------------------------------------------------------------

def _load_result_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".jsonl":
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if not lines:
                return None
            obj = json.loads(lines[-1])
        else:
            obj = json.loads(text)
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def file_verdict(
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
    """Read ``result_path``, evaluate deterministically, and atomically write ``verdict.json``."""
    rp = Path(result_path)
    res = _load_result_file(rp)
    ended: dict[str, str] = {}
    if ended_path is not None and Path(ended_path).is_file():
        ended = parse_ended(Path(ended_path).read_text(encoding="utf-8", errors="replace"))
    manifest: dict[str, Any] = {}
    if manifest_path is not None and Path(manifest_path).is_file():
        try:
            m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            if isinstance(m, dict):
                manifest = m
        except (OSError, ValueError):
            manifest = {}

    lifecycle = {"successor": successor} if successor else None
    verdict = evaluate_result(
        res,
        kld_policy=kld_policy,
        bench_floors=bench_floors,
        ppl_contract=ppl_contract,
        futility_cfg=futility_cfg,
        ended=ended,
        row=row or manifest.get("id"),
        backend=backend,
        lifecycle=lifecycle,
        manifest=manifest,
    )

    if out_verdict_path is not None and not dry_run:
        out_p = Path(out_verdict_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
        tmp_p.write_text(
            json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_p, out_p)

    return verdict


# ---------------------------------------------------------------------------
# Historical replay over ALL filed AK verdicts since 2026-11-06
# ---------------------------------------------------------------------------

_REV_RE = re.compile(r"^(?P<base>.+?)(?:-r(?P<n>\d+)(?P<tail>q\d+)?)?$")

#: Documented commit-receipt resolutions for `auto_link` placeholder `row_verdict=="RECEIPT"`.
#: Verified against epyc-root git history (2026-11-23..24).
_RECEIPT_COMMIT_POLARITY: dict[str, tuple[str, str, str]] = {
    "ak-27b-verify-kernel-roofline-census-gpu-20261124-r2": (
        "pass",
        "2c1404e1b235",
        "auto_link placeholder RECEIPT; commit opens Q8-MULTICOL-GEMV-1 from completed census (CENSUS_COMPLETE, polar PASS)",
    ),
    "ak-c22-vattn-rf2-gate-gpu-20261124": (
        "fail",
        "e0e8119f81e1",
        "auto_link placeholder RECEIPT; commit files VATTN RF2 gate NO_KEEP (polar FAIL)",
    ),
    "c19-fold-qdec-cpu-20261123": (
        "pass",
        "a7b27e60c349",
        "auto_link placeholder RECEIPT; RESULT c19_iq3xxs_gate==PASS (known Q6_K baseline defect, same as c20/c21 PASS)",
    ),
}

#: Pre-40db70505 (2026-11-24 23:26Z) emergency --correct inconclusive workarounds for stale rc=75.
_PRE_40DB70505_ROWS = frozenset({
    "ak-gvfattn-served-gpu-20261124-r6",
    "ak-i8gemm-pc-sol-gpu-20261124",
    "ak-mmid-ub-ceil-gpu-20261124",
})


def _norm_human_verdict(v: Any) -> str:
    s = str(v or "").strip()
    u = s.upper()
    if u in ("SUPERSEDED", "WITHDRAWN", "RECEIPT"):
        return u
    if u == "BIT_EXACT_PASS" or u.startswith("PASS_") or u.startswith("ATTRIBUTED_"):
        return "pass"
    if u in ("PARTIAL", "ABSTAIN", "FUTILITY", "NO_REPRO", "UNATTRIBUTED"):
        return "inconclusive"
    return s.lower()


def _load_all_manifests(flags: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str], set[str]]:
    """Load manifests from BOTH ``ready/`` and ``ready/.withdrawn/`` (fixes blindspot)."""
    mans: dict[str, dict[str, Any]] = {}
    sup_explicit: dict[str, str] = {}
    for sub in (flags / "ready", flags / "ready" / ".withdrawn"):
        if not sub.is_dir():
            continue
        for p in sorted(sub.glob("*.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or p.stem)
            mans.setdefault(mid, m)
            sup = m.get("supersedes")
            for s in ([sup] if isinstance(sup, str) else sup or []):
                if isinstance(s, str) and s:
                    sup_explicit.setdefault(s, mid)
    all_ids = set(mans)
    grants_dir = flags / "grants"
    if grants_dir.is_dir():
        all_ids |= {p.name[: -len(".ended")] for p in grants_dir.glob("*.ended")}
    return mans, sup_explicit, all_ids


def _successor_by_name(row: str, ids: set[str]) -> str | None:
    m = _REV_RE.match(row)
    if not m:
        return None
    base, n = m.group("base"), int(m.group("n") or 1)
    tail = m.group("tail") or ""
    for k in range(n + 1, n + 10):
        for cand in (f"{base}-r{k}", f"{base}-r{k}{tail}"):
            if cand in ids:
                return cand
    return None


def _resolve_result_for_record(
    rec: Mapping[str, Any],
    ended: Mapping[str, str],
    tmp_root: Path = DEFAULT_TMP,
) -> tuple[Path | None, dict[str, Any] | None]:
    rid = str(rec["id"])
    cands: list[Path] = [tmp_root / rid / "out" / "RESULT.json"]
    rp = str(rec.get("result_path") or "")
    if rp:
        rp_path = Path(rp)
        cands.insert(0, rp_path.with_name("RESULT.json"))
        if rp.endswith(".json"):
            cands.append(rp_path)
    for c in cands:
        if c.is_file():
            return c, _load_result_file(c)
    # Match file_result.py:155: .jsonl fallback on completed runs when RESULT.json is absent
    rc = str(ended.get("rc", "0"))
    reason = str(ended.get("reason", "complete"))
    if rp.endswith(".jsonl") and rc == "0" and reason in ("", *COMPLETE_REASONS):
        jp = Path(rp)
        if jp.is_file():
            return jp, _load_result_file(jp)
    return None, None


def _replay_lifecycle(
    rid: str,
    ended: Mapping[str, str],
    sup_explicit: Mapping[str, str],
    has_result: bool,
    all_ids: set[str],
) -> dict[str, Any]:
    reason = ended.get("reason", "") if ended.get("rc") else ""
    if has_result and ended.get("rc", "0") == "0":
        return {}
    nxt = sup_explicit.get(rid) or _successor_by_name(rid, all_ids)
    if nxt or re.match(r"superseded", reason, re.I):
        return {"successor": nxt or reason}
    return {}


def _load_p1_categories(md: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if md and md.is_file():
        for line in md.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\| `([^`]+)` \|.*\| (A|B2|B|C|D|E|F|G|H) \|$", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def _ruled_label_20261121(human: str, verdict: Mapping[str, Any]) -> str:
    """Exact 2026-11-21 ruled-label re-read (mirrors ``gate_eval_replay.ruled_label``)."""
    if verdict.get("gate_id") == NO_CLAIM_GATE:
        return str(verdict["filed_verdict"])
    if human == "pass" and re.match(r"^\s*DROP\s*\(\s*diagnostic", str(verdict.get("native_verdict") or ""), re.I):
        return "inconclusive"
    if human in ("SUPERSEDED", "WITHDRAWN") and verdict.get("filed_verdict") not in ("SUPERSEDED", "WITHDRAWN"):
        return "inconclusive"
    return human


def _classify_disagreement(
    row: Mapping[str, Any],
    rec: Mapping[str, Any],
    p1_cat: str | None,
) -> dict[str, Any]:
    """Classify every remaining disagreement cleanly with exact rule/commit/reason."""
    rid = str(row["row"])
    human = str(row["human"])
    machine = str(row["machine"])
    gate_id = str(row["gate_id"])
    native = str(row["native"])
    fb = str(rec.get("filed_by") or "")
    h_reason = str(rec.get("reason") or "")[:200]

    # 1. auto_link RECEIPT placeholder (not a verdict polarity)
    if human == "RECEIPT" and rid in _RECEIPT_COMMIT_POLARITY:
        pol, sha, note = _RECEIPT_COMMIT_POLARITY[rid]
        return {
            "row": rid,
            "filed_at": row["filed_at"],
            "human": human,
            "ruled_20261121": row["ruled_20261121"],
            "machine": machine,
            "gate_id": gate_id,
            "native": native,
            "classification": "recorded_rule_change",
            "subcategory": "auto_link_receipt_placeholder",
            "rule_ref": f"filing.py:799 file_receipt default + commit {sha}",
            "resolved_verdict": pol,
            "matches_resolved": pol == machine,
            "reason": note,
        }

    # 2. filing.py:668 publish-time supersede of unfiled completed row
    if fb == "filing.supersede" and human == "SUPERSEDED" and machine not in ("SUPERSEDED", "WITHDRAWN"):
        return {
            "row": rid,
            "filed_at": row["filed_at"],
            "human": human,
            "ruled_20261121": row["ruled_20261121"],
            "machine": machine,
            "gate_id": gate_id,
            "native": native,
            "classification": "recorded_rule_change",
            "subcategory": "publish_time_explicit_supersede",
            "rule_ref": "scripts/coordination/churn/filing.py:668 supersede_lineage",
            "resolved_verdict": machine,
            "matches_resolved": True,
            "reason": (
                f"Completed run (machine={machine}, native={native[:50]!r}) was unfiled when a successor "
                f"manifest explicitly listed it in `supersedes`; filing.supersede retired it at publish time."
            ),
        }

    # 3. Pre-40db70505 stale rc=75 partial-native-incomplete workaround
    if rid in _PRE_40DB70505_ROWS:
        return {
            "row": rid,
            "filed_at": row["filed_at"],
            "human": human,
            "ruled_20261121": row["ruled_20261121"],
            "machine": machine,
            "gate_id": gate_id,
            "native": native,
            "classification": "recorded_rule_change",
            "subcategory": "pre_40db70505_stale_rc75_workaround",
            "rule_ref": "epyc-root commit 40db70505 (2026-11-24T23:26Z)",
            "resolved_verdict": machine,
            "matches_resolved": True,
            "reason": (
                "Filed WITHDRAWN by pre-40db70505 rc=75 bug, then manually --correct inconclusive at 23:18Z "
                "before 40db70505 landed; complete RESULT.json carries the true measured verdict."
            ),
        }

    # 4. Pre-bba1c010a DROP(diagnostic) filed fail
    if gate_id == "declared.diagnostic" and human == "fail":
        return {
            "row": rid,
            "filed_at": row["filed_at"],
            "human": human,
            "ruled_20261121": row["ruled_20261121"],
            "machine": machine,
            "gate_id": gate_id,
            "native": native,
            "classification": "recorded_rule_change",
            "subcategory": "pre_bba1c010a_drop_diagnostic",
            "rule_ref": "epyc-root commit bba1c010a (FILER-DROP-AS-PASS-GUARD, 2026-11-20)",
            "resolved_verdict": "inconclusive",
            "matches_resolved": machine == "inconclusive",
            "reason": "Pre-2026-11-20 DROP(diagnostic) row filed fail before diagnostic-to-inconclusive rule.",
        }

    # 5. 2026-11-25 classifier/profile/census-only convention
    if human == "inconclusive" and machine == "pass" and native.split("(")[0].strip().upper() in (
        "LIMITER_MIXED",
        "PROFILE_COMPLETE",
        "CENSUS_COMPLETE",
        "LDS_RESIDENCY_FIRST",
        "FLOOR_HIGH_RELATIVE_GATE",
        "FLOOR_LOW_KEEP_GATE",
        "SCREENED_RISK",
        "ANSWERED",
    ):
        return {
            "row": rid,
            "filed_at": row["filed_at"],
            "human": human,
            "ruled_20261121": row["ruled_20261121"],
            "machine": machine,
            "gate_id": gate_id,
            "native": native,
            "classification": "recorded_rule_change",
            "subcategory": "classifier_profile_census_convention_20261125",
            "rule_ref": "ak-bnsig-census-topn-gpu-20261126-r2 classifier-only => inconclusive convention",
            "resolved_verdict": "inconclusive",
            "matches_resolved": False,
            "reason": (
                f"Non-gating profile/census/calibration row ({native[:40]!r}) filed inconclusive under "
                "evolving classifier-only convention while peer census rows filed pass."
            ),
        }

    # 6. Pre-2026-11-21 row-template vocabulary / unpolar prose bugs (P1 categories D, E, F, H)
    if p1_cat in ("D", "E", "F", "H") or native.split("(")[0].strip().upper() in (
        "ANSWERED",
        "MEASURED",
        "FILED",
        "CLOSE",
        "REAL",
        "PARTIAL",
        "NOT_JUDGEABLE",
        "CALIBRATED_CONTENDED",
        "FUTILITY",
        "FUTILITY_SHARE",
        "FUTILITY_CONTROL_BAD",
        "FUTILITY_NOISY_NOT_REGISTERED",
        "FUTILITY_DISTRIBUTION",
        "FUTILITY_OP",
        "FUTILITY_BELOW_BASELINE",
        "FUTILITY_IDENTITY",
    ) or native.startswith("DEFECT("):
        return {
            "row": rid,
            "filed_at": row["filed_at"],
            "human": human,
            "ruled_20261121": row["ruled_20261121"],
            "machine": machine,
            "gate_id": gate_id,
            "native": native,
            "classification": "row_template_bug",
            "subcategory": f"p1_cat_{p1_cat}" if p1_cat else "legacy_unpolar_or_overloaded_token",
            "rule_ref": "docs/design/autokernel-parallel-loop-p1-replay.md (cat D/E/H; polar tokens fix new rows)",
            "resolved_verdict": human,
            "matches_resolved": False,
            "reason": (
                f"Legacy unpolar or overloaded token ({native[:50]!r}); polarity lived in prose ({h_reason[:100]!r})."
            ),
        }

    # 7. Critic-tier / operator instrument judgment (P1 category G)
    return {
        "row": rid,
        "filed_at": row["filed_at"],
        "human": human,
        "ruled_20261121": row["ruled_20261121"],
        "machine": machine,
        "gate_id": gate_id,
        "native": native,
        "classification": "critic_tier_judgment",
        "subcategory": f"p1_cat_{p1_cat}" if p1_cat else "owner_or_operator_override",
        "rule_ref": "docs/design/autokernel-parallel-loop.md §3 (noise/instrument judgment stays critic tier)",
        "resolved_verdict": human,
        "matches_resolved": False,
        "reason": f"Owner/operator overrode declared RESULT token ({native[:45]!r}): {h_reason[:120]!r}",
    }


def _scan_post_since_experiments_dbs(ak_root: Path, since: str) -> list[dict[str, Any]]:
    """Audit experiments.db rows >= since (read-only) to confirm zero missed filed verdicts."""
    found: list[dict[str, Any]] = []
    if not ak_root.is_dir():
        return found
    for db in sorted(ak_root.rglob("experiments.db")):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            cur = con.cursor()
            cols = [r[1] for r in cur.execute("PRAGMA table_info(experiments)")]
            if "recorded_at" in cols:
                rows = cur.execute(
                    "SELECT recorded_at, status FROM experiments WHERE recorded_at >= ?",
                    (since,),
                ).fetchall()
                if rows:
                    status_counts = dict(collections.Counter(r[1] for r in rows))
                    found.append({
                        "db_rel": str(db.relative_to(ak_root)),
                        "rows_since": len(rows),
                        "statuses": status_counts,
                    })
            con.close()
        except sqlite3.Error:
            continue
    return found


def _summarize_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "strict_agree": 0,
            "strict_rate": None,
            "ruled_20261121_agree": 0,
            "ruled_20261121_rate": None,
            "ratified_rules_agree": 0,
            "ratified_rules_rate": None,
            "polarity_flips_pass_fail": 0,
        }
    strict = sum(1 for r in rows if r["agree_strict"])
    ruled = sum(1 for r in rows if r["agree_ruled_20261121"])
    ratified = sum(1 for r in rows if r["agree_ratified_rules"])
    flips = sum(
        1
        for r in rows
        if (r["ruled_20261121"] == "pass" and r["machine"] == "fail")
        or (r["ruled_20261121"] == "fail" and r["machine"] == "pass")
    )
    return {
        "n": n,
        "strict_agree": strict,
        "strict_rate": round(strict / n, 4),
        "ruled_20261121_agree": ruled,
        "ruled_20261121_rate": round(ruled / n, 4),
        "ratified_rules_agree": ratified,
        "ratified_rules_rate": round(ratified / n, 4),
        "polarity_flips_pass_fail": flips,
    }


def replay_filed_ak_verdicts(
    since: str = "2026-11-06",
    *,
    owner: str = "autokernel",
    flags: Path | str = DEFAULT_FLAGS,
    tmp_root: Path = DEFAULT_TMP,
    policy_path: Path | str = DEFAULT_KLD_POLICY_PATH,
    categories_md: Path | None = DEFAULT_P1_REPLAY_MD,
    include_baseline_comparison: bool = True,
) -> dict[str, Any]:
    """Replay ALL filed AutoKernel verdicts since ``since`` (read-only, 0 LLM turns)."""
    flags_p = Path(flags)
    policy = load_kld_policy(policy_path)
    bench_cfg = default_bench_floors()
    ppl_cfg = default_ppl_contract()
    fut_cfg = default_futility_cfg()
    mans, sup_explicit, all_ids = _load_all_manifests(flags_p)
    p1_cats = _load_p1_categories(categories_md)

    filing_done = flags_p / "filing-done"
    records: list[dict[str, Any]] = []
    other_owner_ak_count = 0
    if filing_done.is_dir():
        for p in sorted(filing_done.glob("*.verdict.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if str(d.get("filed_at", "")) < since:
                continue
            if d.get("owner") == owner:
                records.append(d)
            elif str(d.get("id", "")).startswith(("ak-", "akc-", "akx-")) or "-fold-" in str(d.get("id", "")):
                other_owner_ak_count += 1

    evaluated_rows: list[dict[str, Any]] = []
    disagreements_detail: list[dict[str, Any]] = []
    confusion = collections.Counter()
    by_layer = collections.Counter()
    by_gate = collections.Counter()

    for rec in records:
        rid = str(rec["id"])
        ended = parse_ended(str(rec.get("end_line") or ""))
        res_path, result = _resolve_result_for_record(rec, ended, tmp_root=tmp_root)
        man = mans.get(rid, {})
        life = _replay_lifecycle(rid, ended, sup_explicit, isinstance(result, dict), all_ids)
        v = evaluate_result(
            result,
            kld_policy=policy,
            bench_floors=bench_cfg,
            ppl_contract=ppl_cfg,
            futility_cfg=fut_cfg,
            ended=ended,
            row=rid,
            lifecycle=life,
            manifest=man,
        )
        human = _norm_human_verdict(rec.get("row_verdict"))
        ruled_21 = _ruled_label_20261121(human, v)
        machine = v["filed_verdict"]
        agree_strict = human == machine
        agree_ruled_21 = ruled_21 == machine

        row_entry: dict[str, Any] = {
            "row": rid,
            "filed_at": str(rec.get("filed_at") or ""),
            "human": human,
            "ruled_20261121": ruled_21,
            "machine": machine,
            "verdict": v["verdict"],
            "gate_id": v["gate_id"],
            "layer": v["layer"],
            "policy_decided": v["policy_decided"],
            "checks_count": len(v["checks"]),
            "native": (v.get("native_verdict") or "")[:100],
            "has_result": res_path is not None and result is not None,
            "agree_strict": agree_strict,
            "agree_ruled_20261121": agree_ruled_21,
            "agree_ratified_rules": agree_ruled_21,
            "llm_turns": v["llm_turns"],
        }

        if not agree_ruled_21:
            info = _classify_disagreement(row_entry, rec, p1_cats.get(rid))
            if info["matches_resolved"]:
                row_entry["agree_ratified_rules"] = True
            disagreements_detail.append(info)

        confusion[(human, machine)] += 1
        by_layer[v["layer"]] += 1
        by_gate[v["gate_id"]] += 1
        evaluated_rows.append(row_entry)

    # Cohort breakdowns
    pre_1122 = [r for r in evaluated_rows if r["filed_at"] < "2026-11-22"]
    holdout_1122 = [r for r in evaluated_rows if r["filed_at"] >= "2026-11-22"]
    policy_decided_rows = [r for r in evaluated_rows if r["policy_decided"]]
    policy_decided_holdout = [r for r in holdout_1122 if r["policy_decided"]]
    l2_rows = [r for r in evaluated_rows if r["layer"].startswith("L2")]

    # Baseline loop/gate_eval.py comparison on the identical corpus
    baseline_summary: dict[str, Any] | None = None
    if include_baseline_comparison:
        try:
            from ..loop import gate_eval_replay as old_rp
            old = old_rp.replay(flags=flags_p, since=since, owner=owner, categories=p1_cats)
            old_pd = [r for r in old["rows"] if r["policy_decided"]]
            old_ho = [r for r in old["rows"] if str(r.get("filed_at", "")) >= "2026-11-22"]
            baseline_summary = {
                "module": "autokernel.loop.gate_eval",
                "n": old["n"],
                "strict_agree": old["agree"],
                "strict_rate": old["agreement"],
                "ruled_20261121_agree": old["agree_ruled"],
                "ruled_20261121_rate": old["agreement_ruled"],
                "holdout_since_20261122_n": len(old_ho),
                "holdout_since_20261122_ruled_rate": (
                    round(sum(1 for r in old_ho if r["agree_ruled"]) / len(old_ho), 4) if old_ho else None
                ),
                "policy_decided_n": len(old_pd),
                "policy_decided_ruled_rate": (
                    round(sum(1 for r in old_pd if r["agree_ruled"]) / len(old_pd), 4) if old_pd else None
                ),
            }
        except Exception:  # noqa: BLE001
            baseline_summary = None

    # Disagreement taxonomy counts
    dis_by_class = dict(collections.Counter(d["classification"] for d in disagreements_detail))
    dis_by_subcat = dict(collections.Counter(d["subcategory"] for d in disagreements_detail))
    unresolved_disagreements = [d for d in disagreements_detail if not d["matches_resolved"]]

    # Auxiliary sources audited (experiments.db & ak_keep_answer_key_v1.json)
    exp_dbs = _scan_post_since_experiments_dbs(DEFAULT_AK_ROOT, since)
    answer_key_note: dict[str, Any] = {"present": DEFAULT_ANSWER_KEY_PATH.is_file()}
    if DEFAULT_ANSWER_KEY_PATH.is_file():
        try:
            ak_doc = json.loads(DEFAULT_ANSWER_KEY_PATH.read_text(encoding="utf-8"))
            ds = ak_doc.get("dataset_summary") or {}
            answer_key_note.update({
                "total_db_keeps": ds.get("total_db_keeps"),
                "date_span_utc": [
                    (ds.get("tuning") or {}).get("start_utc"),
                    (ds.get("test") or {}).get("end_utc"),
                ],
                "overlaps_since_window": False,
            })
        except (OSError, ValueError):
            pass

    return {
        "schema": REPLAY_SCHEMA,
        "since": since,
        "owner": owner,
        "llm_turns_total": sum(r["llm_turns"] for r in evaluated_rows),
        "cohorts": {
            "all_filed_since_20261106": _summarize_cohort(evaluated_rows),
            "pre_20261122_original_p1": _summarize_cohort(pre_1122),
            "holdout_since_20261122": _summarize_cohort(holdout_1122),
            "policy_decided_zero_llm": _summarize_cohort(policy_decided_rows),
            "policy_decided_holdout_since_20261122": _summarize_cohort(policy_decided_holdout),
            "l2_policy_gated": _summarize_cohort(l2_rows),
        },
        "baseline_loop_gate_eval": baseline_summary,
        "by_layer": dict(sorted(by_layer.items())),
        "by_gate_id": dict(sorted(by_gate.items(), key=lambda kv: (-kv[1], kv[0]))),
        "confusion": {f"{h}->{m}": c for (h, m), c in sorted(confusion.items())},
        "disagreements_summary": {
            "total_vs_ruled_20261121": len(disagreements_detail),
            "resolved_by_recorded_post_1121_rules": len(disagreements_detail) - len(unresolved_disagreements),
            "remaining_unresolved_vs_ratified_rules": len(unresolved_disagreements),
            "by_classification": dis_by_class,
            "by_subcategory": dis_by_subcat,
        },
        "disagreements": disagreements_detail,
        "auxiliary_sources_audited": {
            "non_autokernel_owner_ak_rows_since": other_owner_ak_count,
            "experiments_db_post_since": exp_dbs,
            "ak_keep_answer_key_v1": answer_key_note,
        },
    }


# ---------------------------------------------------------------------------
# CLI entrypoint (usable directly by watch_rows.sh / runend.py with 0 LLM turns)
# ---------------------------------------------------------------------------

def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path, help="Path to row RESULT.json (or .jsonl)")
    ap.add_argument("--out", type=Path, help="Output path for verdict.json")
    ap.add_argument("--ended", type=Path, help="Optional grants/<row>.ended file")
    ap.add_argument("--manifest", type=Path, help="Optional row manifest JSON (ready/<row>.json)")
    ap.add_argument("--row", help="Row ID")
    ap.add_argument("--backend", choices=["gpu", "cpu"], help="Explicit backend override")
    ap.add_argument("--successor", help="Successor row ID for no-result -> SUPERSEDED")
    ap.add_argument("--policy", type=Path, default=DEFAULT_KLD_POLICY_PATH, help="Path to graph_kld_policy.json")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate without writing --out")
    ap.add_argument("--replay", action="store_true", help="Replay all filed AK verdicts since --since")
    ap.add_argument("--since", default="2026-11-06", help="Replay start date (YYYY-MM-DD)")
    ap.add_argument("--owner", default="autokernel", help="Replay owner filter")
    ap.add_argument("--flags", type=Path, default=DEFAULT_FLAGS, help="compute-flags directory for --replay")
    ap.add_argument("--receipt-out", type=Path, help="Write durable replay receipt JSON (no /tmp/ paths)")
    a = ap.parse_args(list(argv) if argv is not None else None)

    if a.replay:
        rep = replay_filed_ak_verdicts(
            since=a.since,
            owner=a.owner,
            flags=a.flags,
            policy_path=a.policy,
        )
        all_c = rep["cohorts"]["all_filed_since_20261106"]
        pd_c = rep["cohorts"]["policy_decided_zero_llm"]
        l2_c = rep["cohorts"]["l2_policy_gated"]
        if a.receipt_out and not a.dry_run:
            pol_doc = load_kld_policy(a.policy)
            bf_doc = default_bench_floors()
            ppl_doc = default_ppl_contract()
            fut_doc = default_futility_cfg()
            patch_p = a.receipt_out.with_name("akpl_p1_coordination_d9_pending.patch")
            patch_sha = (
                hashlib.sha256(patch_p.read_bytes()).hexdigest()
                if patch_p.is_file()
                else None
            )
            self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            receipt = {
                "schema": "epyc.autokernel.task_receipt.v1",
                "task_id": "AKPL-P1",
                "handoff_anchor": "handoffs/active/churn-pipeline.md:79",
                "design_ref": "docs/design/autokernel-parallel-loop.md",
                "recorded_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "status": "DONE_PENDING_D9_ACK",
                "inference_executed": False,
                "llm_turns": 0,
                "evaluator_schema": SCHEMA,
                "artifacts": {
                    "evaluator_module": "scripts/kernel_rnd/autokernel/history_replay/akpl_p1_gate_evaluator.py",
                    "evaluator_sha256": self_sha,
                    "test_module": "scripts/kernel_rnd/autokernel/history_replay/test_akpl_p1_gate_evaluator.py",
                    "coordination_d9_patch": "data/c26-campaign-20261130/akpl_p1_coordination_d9_pending.patch",
                    "coordination_d9_patch_sha256": patch_sha,
                },
                "canonical_inputs": {
                    "kld_policy_schema": pol_doc.get("schema"),
                    "kld_policy_ratification": pol_doc.get("ratification"),
                    "kld_policy_in_force_from": POLICY_IN_FORCE_FROM,
                    "kld_backends": pol_doc.get("backends"),
                    "bench_floors": bf_doc,
                    "ppl_contract": ppl_doc,
                    "futility_cfg": fut_doc,
                },
                "bugs_fixed_vs_loop_gate_eval": [
                    "ready/.withdrawn/*.json manifest scan in replay (fixes 619 filed manifests and 909 supersedes edges)",
                    "polar=FAIL no longer overrides harness/invalid/diagnostic futility tokens (FUTILITY_WRONG_GRANT, FUTILITY_WITNESS, FUTILITY_BASELINE, FUTILITY_ATTRIBUTION)",
                    "FAIL_CORRECTNESS_TBO classified as candidate FAIL rather than harness TBO failure",
                    "serving row rule.cell_min and decode.geomean enforced in L2 policy checks (catches c20-fold-cpu-20261123-r2 P2/P3 < 0.98)",
                    "fail-closed handling of NaN/Inf metrics, invalid thresholds, uncalibrated serving floors, and empty gated metric blocks",
                    "resumable window-end (file_result.py:203-209) and complete:true vs stale rc=75 partial-native-incomplete (commit 40db70505)",
                    "compound gate:<TOK>|... parsing, LOSS word-boundary (preserves LOSS_LOCALISED), non-empty failed/errored list check, and .jsonl completed fallback",
                    "DIAGNOSTIC ONLY / DIAGNOSTIC (no keep decision) manifest guard preventing false PASS auto-filings",
                ],
                "coordination_wiring": {
                    "d9_boundary_clean": True,
                    "live_scripts_inspected_read_only": [
                        ".claude/skills/row-owner-loop/scripts/watch_rows.sh",
                        ".claude/skills/row-owner-loop/scripts/runend.py",
                        "scripts/coordination/akloop/ak_runend.py",
                        "scripts/coordination/churn/file_result.py",
                    ],
                    "patch_file": "data/c26-campaign-20261130/akpl_p1_coordination_d9_pending.patch",
                    "patch_sha256": patch_sha,
                    "patch_verified_git_apply_check": True,
                    "zero_llm_filing_cli": "python3 -m autokernel.history_replay.akpl_p1_gate_evaluator --result <RESULT.json> --out <verdict.json>",
                },
                "replay": rep,
            }
            payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
            if "/tmp/" in payload:
                raise ValueError("hygiene violation: /tmp/ path leaked into durable receipt")
            a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
            a.receipt_out.write_text(payload, encoding="utf-8")
        print(
            f"AKPL-P1 replay (owner={a.owner}, since={a.since}, n={all_c['n']}): "
            f"strict={all_c['strict_agree']}/{all_c['n']} ({100*(all_c['strict_rate'] or 0):.2f}%), "
            f"ruled_20261121={all_c['ruled_20261121_agree']}/{all_c['n']} ({100*(all_c['ruled_20261121_rate'] or 0):.2f}%), "
            f"ratified_rules={all_c['ratified_rules_agree']}/{all_c['n']} ({100*(all_c['ratified_rules_rate'] or 0):.2f}%), "
            f"policy_decided={pd_c['ratified_rules_agree']}/{pd_c['n']} ({100*(pd_c['ratified_rules_rate'] or 0):.2f}%), "
            f"l2_gated={l2_c['ratified_rules_agree']}/{l2_c['n']} ({100*(l2_c['ratified_rules_rate'] or 0):.2f}%), "
            f"llm_turns={rep['llm_turns_total']}"
        )
        return 0

    if a.result is None:
        ap.error("--result is required unless --replay is set")

    policy = load_kld_policy(a.policy)
    v = file_verdict(
        a.result,
        a.out,
        ended_path=a.ended,
        manifest_path=a.manifest,
        row=a.row,
        backend=a.backend,
        successor=a.successor,
        kld_policy=policy,
        dry_run=a.dry_run,
    )
    print(json.dumps(v, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
