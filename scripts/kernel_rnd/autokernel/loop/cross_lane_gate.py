"""Cross-lane quality gate: is a lane's ppl_contract keep admissible at GLOBAL promotion?

A low-bit lane's keep is accepted under the layered ppl_contract (loop/gates.py, section
"ppl_contract numerics"), not bit-exactness. The global champion advances across lanes, so
promotion must decide per lane whether that lane's own contract evidence covers the exact
candidate being promoted. Pure: it takes evidence mappings and returns verdicts; it runs
nothing and measures nothing. Fail CLOSED: absent, malformed, non-finite, mismatched or
under-sized evidence refuses. Thresholds are the contract's own (imported or mirrored
verbatim from gates.py); this module never defines a looser one.

Lane evidence (one mapping per lane):
  lane, candidate_commit, anchor_commit
  nmse:      {served_shapes: bool, widths: [int], quant_types: [str], max_nmse: float}
  ppl:       {anchor_ppl, candidate_ppl, reference_ppl}   (wikitext2)
  coherence: {prompts: [{prompt_tokens, agreement}], reference_agreement: [float]}
  canary:    {tokens, distinct4_ratio, anchor_distinct4_ratio, longest_repeat_run}
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from . import gates

EVIDENCE_SCHEMA = "epyc.autokernel.cross_lane_evidence.v1"
_SAFE_LANE_RE = re.compile(r"^[A-Za-z0-9._-]+$")

#: test-backend-ops' MUL_MAT / MUL_MAT_ID per-case NMSE bound the contract's layer (a) uses.
NMSE_BOUND = 5e-4
PPL_REL_BAR = gates.PPL_REL_BAR
AGREEMENT_FLOOR = gates.PPL_CONTRACT_AGREEMENT_FLOOR
PROD_PROMPT_TOKENS_MIN = gates.PPL_CONTRACT_PROD_PROMPT_TOKENS_MIN
PROD_PROMPT_COUNT_MIN = gates.PPL_CONTRACT_PROD_PROMPT_COUNT_MIN
CANARY_TOKENS_MIN = gates.PPL_CONTRACT_CANARY_TOKENS
CANARY_MAX_REPEAT_RUN = gates.PPL_CONTRACT_CANARY_MAX_REPEAT_RUN
CANARY_DISTINCT4_DROP = gates.PPL_CONTRACT_CANARY_DISTINCT4_DROP
SERVED_WIDTHS = frozenset(gates.PPL_CONTRACT_SERVED_WIDTHS)


@dataclass(frozen=True)
class LaneVerdict:
    lane: str
    admissible: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PromotionVerdict:
    admissible: bool
    lanes: tuple[LaneVerdict, ...]
    reasons: tuple[str, ...]


def _num(v: Any) -> "float | None":
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def lane_verdict(ev: Any, *, candidate_commit: str) -> LaneVerdict:
    """Layers (a)-(d) for one lane, all required; every failure is recorded."""
    if not isinstance(ev, Mapping):
        return LaneVerdict("?", False, ("lane evidence is not a mapping",))
    lane = str(ev.get("lane") or "?")
    bad: list[str] = []

    def need(name: str) -> Mapping:
        v = ev.get(name)
        if not isinstance(v, Mapping):
            bad.append(f"{name}: evidence missing")
            return {}
        return v

    if not ev.get("lane"):
        bad.append("lane name missing")
    if "schema" in ev and ev.get("schema") != EVIDENCE_SCHEMA:
        bad.append(f"schema {ev.get('schema')!r} != {EVIDENCE_SCHEMA!r}")
    if "model_id" in ev and (not isinstance(ev.get("model_id"), str) or not ev.get("model_id", "").strip()):
        bad.append("model_id missing or invalid")
    if not candidate_commit or ev.get("candidate_commit") != candidate_commit:
        bad.append("candidate_commit differs from the promoted commit: evidence is for a different build")
    if not ev.get("anchor_commit"):
        bad.append("anchor_commit missing")

    n = need("nmse")
    if n:
        mx = _num(n.get("max_nmse"))
        if n.get("served_shapes") is not True:
            bad.append("nmse: not measured on served shapes")
        widths = n.get("widths")
        if not isinstance(widths, (list, tuple)) or not SERVED_WIDTHS <= set(widths):
            bad.append(f"nmse: served widths {sorted(SERVED_WIDTHS)} not all covered")
        if not n.get("quant_types"):
            bad.append("nmse: no quant types listed")
        if mx is None:
            bad.append("nmse: max_nmse missing or non-finite")
        elif mx > NMSE_BOUND:
            bad.append(f"nmse: max {mx:.3g} > bound {NMSE_BOUND:.3g}")

    p = need("ppl")
    if p:
        a, c, r = (_num(p.get(k)) for k in ("anchor_ppl", "candidate_ppl", "reference_ppl"))
        if a is None or c is None or a <= 0 or c <= 0:
            bad.append("ppl: anchor/candidate ppl missing or non-positive")
        else:
            if abs(c - a) / a > PPL_REL_BAR:
                bad.append(f"ppl: |delta| {abs(c - a) / a:.4%} > {PPL_REL_BAR:.2%} vs anchor")
            if r is None or r <= 0:
                bad.append("ppl: fixed-reference ppl missing (cumulative drift unbounded)")
            elif abs(c - r) / r > PPL_REL_BAR and abs(c - r) / r > abs(a - r) / r:
                bad.append(f"ppl: cumulative drift vs fixed reference {abs(c - r) / r:.4%} exceeds {PPL_REL_BAR:.2%}")

    co = need("coherence")
    if co:
        prompts = co.get("prompts")
        ok_prompts = [q for q in prompts if isinstance(q, Mapping)] if isinstance(prompts, (list, tuple)) else []
        prod = [q for q in ok_prompts if (_num(q.get("prompt_tokens")) or 0) >= PROD_PROMPT_TOKENS_MIN]
        if len(prod) < PROD_PROMPT_COUNT_MIN:
            bad.append(f"coherence: {len(prod)} production-length prompts (>= {PROD_PROMPT_TOKENS_MIN} tokens), "
                       f"need {PROD_PROMPT_COUNT_MIN}")
        for i, q in enumerate(prod):
            ag = _num(q.get("agreement"))
            if ag is None or ag < AGREEMENT_FLOOR:
                bad.append(f"coherence: prompt {i} agreement {ag} below floor {AGREEMENT_FLOOR}")
        ref = co.get("reference_agreement")
        if not isinstance(ref, (list, tuple)) or len(ref) < PROD_PROMPT_COUNT_MIN or \
                any((_num(x) is None or _num(x) < AGREEMENT_FLOOR) for x in ref):
            bad.append("coherence: agreement vs fixed reference missing or below floor")

    cn = need("canary")
    if cn:
        toks, d4, d4a, run = (_num(cn.get(k)) for k in
                              ("tokens", "distinct4_ratio", "anchor_distinct4_ratio", "longest_repeat_run"))
        if toks is None or toks < CANARY_TOKENS_MIN:
            bad.append(f"canary: {toks} tokens < {CANARY_TOKENS_MIN}")
        if d4 is None or d4a is None or run is None:
            bad.append("canary: repetition metrics missing")
        else:
            if d4 < d4a - CANARY_DISTINCT4_DROP:
                bad.append(f"canary: distinct-4gram {d4:.3f} dropped > {CANARY_DISTINCT4_DROP} below anchor {d4a:.3f}")
            if run > CANARY_MAX_REPEAT_RUN:
                bad.append(f"canary: longest repeat run {run:g} > {CANARY_MAX_REPEAT_RUN}")
    return LaneVerdict(lane, not bad, tuple(bad))


def promotion_verdict(candidate_commit: str, ppl_contract_lanes: Any,
                      lane_evidence: Mapping[str, Any]) -> PromotionVerdict:
    """Global-champion promotion: every lane that carries a ppl_contract keep needs its own
    admissible evidence for `candidate_commit`. `ppl_contract_lanes` = lanes whose bundle
    includes such a keep (from the ledger/trailer); a lane listed but without evidence refuses.
    An empty lane list is vacuous, so it refuses too (cannot prove nothing was folded)."""
    lanes = sorted({str(x) for x in ppl_contract_lanes}) if isinstance(ppl_contract_lanes, (list, tuple, set, frozenset)) else []
    if not lanes:
        return PromotionVerdict(False, (), ("no ppl_contract lanes declared: nothing to accept, refusing vacuous pass",))
    out = []
    for lane in lanes:
        ev = lane_evidence.get(lane) if isinstance(lane_evidence, Mapping) else None
        if ev is None:
            out.append(LaneVerdict(lane, False, ("no lane evidence supplied",)))
            continue
        v = lane_verdict(ev, candidate_commit=candidate_commit)
        if v.lane != lane:
            v = LaneVerdict(lane, False, v.reasons + (f"evidence names lane {v.lane!r}",))
        out.append(v)
    refused = [v.lane for v in out if not v.admissible]
    return PromotionVerdict(not refused, tuple(out),
                            tuple(f"lane {x} refused" for x in refused))


EVIDENCE_DIR = "cross_lane"


def load_lane_evidence(store: Any) -> dict[str, Any]:
    """Read ``<store>/cross_lane/<lane>.json`` into ``{lane: evidence}``. Unreadable or
    non-object files are skipped, so a damaged record can only REFUSE (no evidence)."""
    out: dict[str, Any] = {}
    root = Path(store) / EVIDENCE_DIR if store is not None else None
    if root is None or not root.is_dir():
        return out
    for path in sorted(root.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            out[path.stem] = doc
    return out


def _valid_lane_name(lane: Any) -> str:
    if not isinstance(lane, str) or not lane or lane in (".", "..") or not _SAFE_LANE_RE.fullmatch(lane):
        raise ValueError(f"invalid cross-lane identifier: {lane!r}")
    return lane


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required")
    return value.strip()


def _int_num(v: Any) -> "int | None":
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def _copy_optional_nums(src: Mapping[str, Any], dst: dict[str, Any], keys: tuple[str, ...]) -> None:
    for key in keys:
        val = _num(src.get(key))
        if val is not None:
            dst[key] = val


def _normalize_nmse(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("nmse layer metrics missing")
    widths = sorted({w for w in (raw.get("widths") or ()) if _int_num(w) is not None})
    quants = sorted({q.strip() for q in (raw.get("quant_types") or ()) if isinstance(q, str) and q.strip()})
    out: dict[str, Any] = {
        "served_shapes": raw.get("served_shapes") is True,
        "widths": widths,
        "quant_types": quants,
        "max_nmse": _num(raw.get("max_nmse")),
    }
    _copy_optional_nums(raw, out, ("max_nmse_bound", "case_count", "routed_case_count",
                                   "repack_case_count", "repack_max_nmse", "repack_maxrel"))
    return out


def _normalize_ppl(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("ppl layer metrics missing")
    a, c, r = (_num(raw.get(k)) for k in ("anchor_ppl", "candidate_ppl", "reference_ppl"))
    out: dict[str, Any] = {"anchor_ppl": a, "candidate_ppl": c, "reference_ppl": r}
    if a is not None and c is not None and a > 0 and c > 0:
        out["abs_delta_ppl"] = abs(c - a)
        out["rel_delta_vs_anchor"] = abs(c - a) / a
    if r is not None and r > 0:
        if c is not None and c > 0:
            out["rel_drift_vs_reference"] = abs(c - r) / r
        if a is not None and a > 0:
            out["anchor_drift_vs_reference"] = abs(a - r) / r
    return out


def _normalize_coherence(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("coherence layer metrics missing")
    prompts_out: list[dict[str, Any]] = []
    ref_out: list[float] = []
    raw_ref = raw.get("reference_agreement")
    if isinstance(raw_ref, (list, tuple)):
        for item in raw_ref:
            val = _num(item)
            if val is not None:
                ref_out.append(val)
    for idx, q in enumerate(raw.get("prompts") or ()):
        if not isinstance(q, Mapping):
            continue
        ptok = _int_num(q.get("prompt_tokens"))
        ag = _num(q.get("agreement"))
        entry: dict[str, Any] = {
            "prompt_index": _int_num(q.get("prompt_index")) if _int_num(q.get("prompt_index")) is not None else idx,
            "prompt_tokens": ptok,
            "agreement": ag,
        }
        _copy_optional_nums(q, entry, ("reference_agreement", "anchor_reference_agreement", "first_divergence"))
        prompts_out.append(entry)
    agreements = [p["agreement"] for p in prompts_out if p["agreement"] is not None]
    out: dict[str, Any] = {"prompts": prompts_out, "reference_agreement": ref_out}
    if agreements:
        out["worst_agreement"] = min(agreements)
    return out


def _normalize_canary(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("canary layer metrics missing")
    toks = _int_num(raw.get("tokens"))
    out: dict[str, Any] = {
        "tokens": toks if toks is not None else _num(raw.get("tokens")),
        "distinct4_ratio": _num(raw.get("distinct4_ratio")),
        "anchor_distinct4_ratio": _num(raw.get("anchor_distinct4_ratio")),
        "longest_repeat_run": _num(raw.get("longest_repeat_run")),
    }
    _copy_optional_nums(raw, out, (
        "tail_distinct4_ratio", "anchor_tail_distinct4_ratio", "anchor_longest_repeat_run",
        "reference_distinct4_ratio", "reference_tail_distinct4_ratio", "reference_longest_repeat_run",
        "agreement_vs_anchor", "agreement_vs_reference", "anchor_agreement_vs_reference",
    ))
    return out


def build_lane_evidence(*, lane: str, candidate_commit: str, anchor_commit: str,
                        metrics: Mapping[str, Any], model_id: str | None = None,
                        model_path: str | None = None,
                        allow_failing: bool = False) -> dict[str, Any]:
    """Assemble and validate one lane's four-layer cross-lane evidence payload."""
    clean_lane = _valid_lane_name(lane)
    cand = _require_nonempty_str(candidate_commit, "candidate_commit")
    anch = _require_nonempty_str(anchor_commit, "anchor_commit")
    if isinstance(model_id, str) and model_id.strip():
        resolved_model_id = model_id.strip()
    elif isinstance(model_path, str) and model_path.strip():
        resolved_model_id = Path(model_path).stem or Path(model_path).name
    else:
        raise ValueError("model_id or model_path is required")
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    canary_raw = metrics.get("canary") if "canary" in metrics else metrics.get("long_canary")
    doc: dict[str, Any] = {
        "schema": EVIDENCE_SCHEMA,
        "lane": clean_lane,
        "model_id": resolved_model_id,
        **({"model_path": str(model_path)} if model_path else {}),
        "candidate_commit": cand,
        "anchor_commit": anch,
        "emitted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "nmse": _normalize_nmse(metrics.get("nmse")),
        "ppl": _normalize_ppl(metrics.get("ppl")),
        "coherence": _normalize_coherence(metrics.get("coherence")),
        "canary": _normalize_canary(canary_raw),
    }
    verdict = lane_verdict(doc, candidate_commit=cand)
    if not allow_failing and not verdict.admissible:
        raise ValueError("cross-lane evidence failed validation: " + "; ".join(verdict.reasons))
    return doc


def write_lane_evidence(store: Any, evidence: Mapping[str, Any], *,
                        candidate_commit: str | None = None,
                        allow_failing: bool = False) -> Path:
    """Atomically write ``<store>/cross_lane/<lane>.json`` (temp-in-same-dir + os.replace)."""
    if store is None:
        raise ValueError("store is required")
    if not isinstance(evidence, Mapping):
        raise ValueError("evidence must be a mapping")
    lane = _valid_lane_name(evidence.get("lane"))
    commit = candidate_commit or evidence.get("candidate_commit")
    if not isinstance(commit, str) or not commit.strip():
        raise ValueError("candidate_commit is required")
    if not allow_failing:
        verdict = lane_verdict(evidence, candidate_commit=commit.strip())
        if not verdict.admissible:
            raise ValueError("refusing to write non-admissible cross-lane evidence: "
                             + "; ".join(verdict.reasons))
    payload = json.dumps(dict(evidence), indent=2, sort_keys=True, allow_nan=False) + "\n"
    dest_dir = Path(store) / EVIDENCE_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{lane}.json"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{lane}.", suffix=".tmp", dir=str(dest_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def emit_lane_evidence(*, store: Any, lane: str, candidate_commit: str, anchor_commit: str,
                       metrics: Mapping[str, Any], model_id: str | None = None,
                       model_path: str | None = None) -> Path:
    """Validate four-layer metrics and atomically emit ``<store>/cross_lane/<lane>.json``."""
    doc = build_lane_evidence(
        lane=lane, candidate_commit=candidate_commit, anchor_commit=anchor_commit,
        metrics=metrics, model_id=model_id, model_path=model_path,
    )
    return write_lane_evidence(store, doc, candidate_commit=candidate_commit)


def fold_verdict(commits: Any, lanes: Any, lane_evidence: Any) -> dict[str, Any]:
    """Promotion-path adapter: the promoted commit is the last of the series."""
    commits = list(commits)
    v = promotion_verdict(commits[-1] if commits else "", lanes, lane_evidence or {})
    return {"admissible": v.admissible, "reasons": list(v.reasons),
            "lanes": {x.lane: {"admissible": x.admissible, "reasons": list(x.reasons)}
                      for x in v.lanes}}


__all__ = [
    "EVIDENCE_DIR", "EVIDENCE_SCHEMA", "build_lane_evidence", "emit_lane_evidence",
    "fold_verdict", "load_lane_evidence", "write_lane_evidence", "LaneVerdict",
    "PromotionVerdict", "lane_verdict", "promotion_verdict", "NMSE_BOUND",
]
