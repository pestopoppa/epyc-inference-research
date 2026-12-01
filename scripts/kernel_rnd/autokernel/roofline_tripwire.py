#!/usr/bin/env python3
"""Pre-keep roofline-plausibility tripwire (AK-ROOFLINE-TRIPWIRE-1 / intake-2864 L5).

Before admitting a keep, computes implied achieved bandwidth (GB/s) from either:
  1. Direct measured achieved GB/s,
  2. Byte traffic divided by candidate elapsed time (or anchor time / speedup),
  3. Whole-step throughput (tok/s) times active bytes per step, or
  4. Baseline op bandwidth times measured speedup ratio,

and compares against the measured parity ceiling read from
`loop/census/mi210_bandwidth_census.json`:
  - MI210 GPU: `census["ceiling_gbps"]` (1638.0 GB/s; supersedes legacy 1500)
  - CPU quarter-24t: `census["cpu"]["ceiling_gbps"]["quarter-24t"]` (129.0 GB/s)
  - CPU half-48t: `census["cpu"]["ceiling_gbps"]["half-48t"]` (259.8 GB/s)
  - CPU q0q2-72t: derived 3x quarter-24t capped by full-host (387.0 GB/s)
  - CPU full-host: `census["cpu"]["ceiling_gbps"]["full-host"]` (520.0 GB/s)

Contract:
  - Any candidate whose implied achieved bandwidth exceeds its lane/op ceiling
    is marked `SUSPECT` (`hold=True`, `rejected=False`) and requires a
    `("correctness", "residency")` re-check before keep admission.
  - The tripwire NEVER rejects a candidate; it only holds above-ceiling keeps.
  - Non-bandwidth / launch-bound ops lacking byte traffic return `NOT_APPLICABLE`
    (`hold=False`, `rejected=False`) so they never false-hold.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "epyc.autokernel.roofline_tripwire.v1"
ROOFLINE_GATE_NAME = "roofline_plausibility"

STATUS_PLAUSIBLE = "PLAUSIBLE"
STATUS_SUSPECT = "SUSPECT"
STATUS_NOT_APPLICABLE = "NOT_APPLICABLE"

SUSPECT_REQUIRED_RECHECKS: tuple[str, ...] = ("correctness", "residency")

DEFAULT_CENSUS_PATH = (
    Path(__file__).resolve().parent / "loop" / "census" / "mi210_bandwidth_census.json"
)

#: Post-2026-11-29 DDR5-5600 + DF channel interleave ON reference measurements
#: (E22-cpu-membw-ddr5-5600-20261129). Carried as metadata alongside authoritative
#: census parity ceilings (MI210 1638.0, CPU quarter 129.0, half-48t 259.8, full 520.0).
E22_CPU_MEMBW_METADATA: dict[str, Any] = {
    "era": "E22-cpu-membw-ddr5-5600-20261129",
    "ddr5_speed_mt": 5600,
    "df_channel_interleave": "ON",
    "quarter_24t_gbps_range": [117.8, 124.8],
    "half_48t_gbps": 248.8,
    "full_host_96t_interleaved_gbps": 485.9,
    "full_host_96t_local_gbps": 539.3,
    "note": (
        "Post-2026-11-29 DDR5-5600 + DF interleave ON host bandwidth reference "
        "(539.3 GB/s local / 485.9 GB/s interleaved). Authoritative tripwire gate "
        "ceilings are read dynamically from mi210_bandwidth_census.json."
    ),
}

_LANE_ALIASES: dict[str, str] = {
    "gpu": "mi210",
    "mi210": "mi210",
    "rocm": "mi210",
    "rocm0": "mi210",
    "hip": "mi210",
    "gfx90a": "mi210",
    "cuda": "mi210",
    "cpu-quarter": "cpu-quarter-24t",
    "cpu_quarter": "cpu-quarter-24t",
    "cpu-quarter-24t": "cpu-quarter-24t",
    "cpu_quarter_24t": "cpu-quarter-24t",
    "quarter": "cpu-quarter-24t",
    "quarter-24t": "cpu-quarter-24t",
    "quarter_24t": "cpu-quarter-24t",
    "24t": "cpu-quarter-24t",
    "q0": "cpu-quarter-24t",
    "q1": "cpu-quarter-24t",
    "q2": "cpu-quarter-24t",
    "q3": "cpu-quarter-24t",
    "cpu-half": "cpu-half-48t",
    "cpu_half": "cpu-half-48t",
    "cpu-half-48t": "cpu-half-48t",
    "cpu_half_48t": "cpu-half-48t",
    "half": "cpu-half-48t",
    "half-48t": "cpu-half-48t",
    "half_48t": "cpu-half-48t",
    "half-host": "cpu-half-48t",
    "48t": "cpu-half-48t",
    "cpu-q0q2": "cpu-q0q2-72t",
    "cpu_q0q2": "cpu-q0q2-72t",
    "cpu-q0q2-72t": "cpu-q0q2-72t",
    "cpu_q0q2_72t": "cpu-q0q2-72t",
    "q0q2": "cpu-q0q2-72t",
    "q0q2-72t": "cpu-q0q2-72t",
    "q0q2_72t": "cpu-q0q2-72t",
    "72t": "cpu-q0q2-72t",
    "cpu-full": "cpu-full-host",
    "cpu_full": "cpu-full-host",
    "cpu-full-host": "cpu-full-host",
    "cpu_full_host": "cpu-full-host",
    "full-host": "cpu-full-host",
    "full_host": "cpu-full-host",
    "full": "cpu-full-host",
    "96t": "cpu-full-host",
    "cpu": "cpu-full-host",
}


def _finite_pos(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def _finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def normalize_lane(lane: str | None) -> str | None:
    if not isinstance(lane, str) or not lane.strip():
        return None
    key = lane.strip().lower()
    return _LANE_ALIASES.get(key)


@dataclass(frozen=True)
class CensusCeilings:
    """Measured bandwidth ceilings loaded from `mi210_bandwidth_census.json`."""

    census_path: str
    census_sha256: str
    gpu_mi210_gbps: float
    cpu_quarter_gbps: float
    cpu_half_gbps: float
    cpu_q0q2_72t_gbps: float
    cpu_full_host_gbps: float
    parity_ops: tuple[dict[str, Any], ...] = ()

    def lane_ceilings_dict(self) -> dict[str, float]:
        return {
            "mi210": self.gpu_mi210_gbps,
            "cpu-quarter-24t": self.cpu_quarter_gbps,
            "cpu-half-48t": self.cpu_half_gbps,
            "cpu-q0q2-72t": self.cpu_q0q2_72t_gbps,
            "cpu-full-host": self.cpu_full_host_gbps,
        }

    def lookup_parity_op(
        self,
        op_name: str | None,
        *,
        op_path: str | None = None,
    ) -> dict[str, Any] | None:
        if not op_name:
            return None
        needle = op_name.strip().lower()
        path_needle = op_path.strip().lower() if op_path else None
        for entry in self.parity_ops:
            if path_needle and str(entry.get("path", "")).lower() != path_needle:
                continue
            if str(entry.get("op", "")).strip().lower() == needle:
                return entry
        return None

    def ceiling_for_lane(
        self,
        lane: str | None,
        *,
        op_name: str | None = None,
        op_path: str | None = None,
    ) -> tuple[str | None, float | None, str]:
        parity_entry = self.lookup_parity_op(op_name, op_path=op_path)
        canonical = normalize_lane(lane)
        if canonical is None and parity_entry is not None:
            p = str(parity_entry.get("path", "")).lower()
            if "mi210" in p:
                canonical = "mi210"
            elif "cpu" in p:
                rf = _finite_pos(parity_entry.get("roofline_gbps"))
                if rf is not None and abs(rf - self.cpu_quarter_gbps) < 1e-6:
                    canonical = "cpu-quarter-24t"
                else:
                    canonical = "cpu-full-host"

        if parity_entry is not None:
            op_ceiling = _finite_pos(parity_entry.get("roofline_gbps"))
            if op_ceiling is not None and canonical in (None, "mi210", "cpu-quarter-24t"):
                return (
                    canonical or ("mi210" if op_ceiling >= 1000.0 else "cpu-quarter-24t"),
                    op_ceiling,
                    f"census.parity.ops[{parity_entry.get('path')}:{parity_entry.get('op')}].roofline_gbps",
                )

        if canonical == "mi210":
            return canonical, self.gpu_mi210_gbps, "census.ceiling_gbps"
        if canonical == "cpu-quarter-24t":
            return canonical, self.cpu_quarter_gbps, "census.cpu.ceiling_gbps.quarter-24t"
        if canonical == "cpu-half-48t":
            return canonical, self.cpu_half_gbps, "census.cpu.ceiling_gbps.half-48t"
        if canonical == "cpu-q0q2-72t":
            return (
                canonical,
                self.cpu_q0q2_72t_gbps,
                "derived:3x_census.cpu.ceiling_gbps.quarter-24t",
            )
        if canonical == "cpu-full-host":
            return canonical, self.cpu_full_host_gbps, "census.cpu.ceiling_gbps.full-host"
        return None, None, "unknown_lane"

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "census_path": self.census_path,
            "census_sha256": self.census_sha256,
            "authoritative_ceilings_gbps": self.lane_ceilings_dict(),
            "e22_ddr5_5600_reference": dict(E22_CPU_MEMBW_METADATA),
        }


def load_census_ceilings(census_path: Path | str | None = None) -> CensusCeilings:
    """Read authoritative GPU & CPU parity ceilings from `mi210_bandwidth_census.json`."""
    path = Path(census_path) if census_path is not None else DEFAULT_CENSUS_PATH
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))

    gpu = _finite_pos(data.get("ceiling_gbps"))
    if gpu is None:
        raise ValueError(f"Missing/invalid top-level ceiling_gbps in {path}")

    cpu_ceil = (data.get("cpu") or {}).get("ceiling_gbps") or {}
    quarter = _finite_pos(cpu_ceil.get("quarter-24t"))
    half = _finite_pos(cpu_ceil.get("half-48t"))
    full = _finite_pos(cpu_ceil.get("full-host"))
    if quarter is None or full is None:
        raise ValueError(f"Missing/invalid cpu.ceiling_gbps in {path}")
    if half is None:
        half = min(2.0 * quarter, full)
    q0q2 = round(min(3.0 * quarter, full), 4)

    parity_ops = tuple(
        dict(entry)
        for entry in (data.get("parity") or {}).get("ops", ())
        if isinstance(entry, Mapping)
    )
    return CensusCeilings(
        census_path=str(path),
        census_sha256=digest,
        gpu_mi210_gbps=gpu,
        cpu_quarter_gbps=quarter,
        cpu_half_gbps=half,
        cpu_q0q2_72t_gbps=q0q2,
        cpu_full_host_gbps=full,
        parity_ops=parity_ops,
    )


def implied_achieved_gbps(
    *,
    achieved_gbps: float | None = None,
    baseline_gbps: float | None = None,
    speedup_ratio: float | None = None,
    effect_fraction: float | None = None,
    bytes_per_op: float | None = None,
    candidate_us: float | None = None,
    anchor_us: float | None = None,
    candidate_time_s: float | None = None,
    anchor_time_s: float | None = None,
    active_bytes_per_step: float | None = None,
    candidate_tok_s: float | None = None,
    tokens_per_step: float = 1.0,
) -> tuple[float | None, float | None, float | None, str]:
    """Compute implied achieved bandwidth in GB/s (decimal 10^9 B/s, matching census).

    Returns `(achieved_gbps, resolved_baseline_gbps, resolved_speedup_ratio, derivation)`.
    """
    spd = _finite_pos(speedup_ratio)
    if spd is None:
        eff = _finite_num(effect_fraction)
        if eff is not None and (1.0 + eff) > 0.0:
            spd = 1.0 + eff

    base = _finite_pos(baseline_gbps)
    direct = _finite_pos(achieved_gbps)
    if direct is not None:
        return direct, base, spd, "direct_measured_gbps"

    bop = _finite_pos(bytes_per_op)
    c_us = _finite_pos(candidate_us)
    a_us = _finite_pos(anchor_us)
    c_s = _finite_pos(candidate_time_s)
    a_s = _finite_pos(anchor_time_s)

    if bop is not None and c_us is not None:
        if base is None and a_us is not None:
            base = bop / (a_us * 1e3)
        if spd is None and a_us is not None:
            spd = a_us / c_us
        return bop / (c_us * 1e3), base, spd, "bytes_over_candidate_us"

    if bop is not None and c_s is not None:
        if base is None and a_s is not None:
            base = bop / (a_s * 1e9)
        if spd is None and a_s is not None:
            spd = a_s / c_s
        return bop / (c_s * 1e9), base, spd, "bytes_over_candidate_s"

    if bop is not None and a_us is not None and spd is not None:
        anchor_bw = bop / (a_us * 1e3)
        return anchor_bw * spd, anchor_bw, spd, "bytes_over_anchor_us_times_speedup"

    if bop is not None and a_s is not None and spd is not None:
        anchor_bw = bop / (a_s * 1e9)
        return anchor_bw * spd, anchor_bw, spd, "bytes_over_anchor_s_times_speedup"

    step_b = _finite_pos(active_bytes_per_step)
    tps = _finite_pos(candidate_tok_s)
    tok_step = _finite_pos(tokens_per_step) or 1.0
    if step_b is not None and tps is not None:
        steps_s = tps / tok_step
        ach = (steps_s * step_b) / 1e9
        if base is None and spd is not None:
            base = ach / spd
        return ach, base, spd, "tok_s_times_step_bytes"

    if base is not None and spd is not None:
        return base * spd, base, spd, "baseline_gbps_times_speedup"

    return None, base, spd, "insufficient_bandwidth_inputs"


@dataclass(frozen=True)
class RooflineCheck:
    """Result of the pre-keep roofline-plausibility tripwire.

    Invariant: `rejected` is ALWAYS `False`. A `SUSPECT` result places the keep on
    hold pending correctness and residency re-checks (`requires_recheck`).
    """

    status: str
    hold: bool
    rejected: bool
    requires_recheck: tuple[str, ...]
    lane: str | None
    ceiling_gbps: float | None
    ceiling_source: str
    achieved_gbps: float | None
    baseline_gbps: float | None
    speedup_ratio: float | None
    utilization_ratio: float | None
    derivation: str
    reason: str
    census_sha256: str

    def __post_init__(self) -> None:
        if self.rejected:
            raise ValueError("RooflineCheck invariant violated: tripwire must HOLD, never reject")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "status": self.status,
            "hold": self.hold,
            "rejected": False,
            "requires_recheck": list(self.requires_recheck),
            "lane": self.lane,
            "ceiling_gbps": self.ceiling_gbps,
            "ceiling_source": self.ceiling_source,
            "achieved_gbps": round(self.achieved_gbps, 4) if self.achieved_gbps is not None else None,
            "baseline_gbps": round(self.baseline_gbps, 4) if self.baseline_gbps is not None else None,
            "speedup_ratio": round(self.speedup_ratio, 6) if self.speedup_ratio is not None else None,
            "utilization_ratio": (
                round(self.utilization_ratio, 6) if self.utilization_ratio is not None else None
            ),
            "derivation": self.derivation,
            "reason": self.reason,
            "census_sha256": self.census_sha256,
        }


def check_roofline_plausibility(
    *,
    lane: str | None = None,
    op_name: str | None = None,
    op_path: str | None = None,
    achieved_gbps: float | None = None,
    baseline_gbps: float | None = None,
    speedup_ratio: float | None = None,
    effect_fraction: float | None = None,
    bytes_per_op: float | None = None,
    candidate_us: float | None = None,
    anchor_us: float | None = None,
    candidate_time_s: float | None = None,
    anchor_time_s: float | None = None,
    active_bytes_per_step: float | None = None,
    candidate_tok_s: float | None = None,
    tokens_per_step: float = 1.0,
    ceiling_gbps_override: float | None = None,
    census_path: Path | str | None = None,
    ceilings: CensusCeilings | None = None,
) -> RooflineCheck:
    """Evaluate a keep candidate against its lane/op measured bandwidth ceiling.

    Marks any candidate with `achieved_gbps > ceiling_gbps` as `SUSPECT`
    (`hold=True`, `rejected=False`, `requires_recheck=("correctness", "residency")`).
    """
    loaded = ceilings if ceilings is not None else load_census_ceilings(census_path)
    parity_entry = loaded.lookup_parity_op(op_name, op_path=op_path)
    if baseline_gbps is None and parity_entry is not None:
        baseline_gbps = _finite_pos(parity_entry.get("ours_gbps"))

    canonical_lane, ceiling, source = loaded.ceiling_for_lane(
        lane, op_name=op_name, op_path=op_path
    )
    override = _finite_pos(ceiling_gbps_override)
    if override is not None:
        ceiling = override
        source = "explicit_ceiling_override"

    ach, resolved_base, resolved_spd, deriv = implied_achieved_gbps(
        achieved_gbps=achieved_gbps,
        baseline_gbps=baseline_gbps,
        speedup_ratio=speedup_ratio,
        effect_fraction=effect_fraction,
        bytes_per_op=bytes_per_op,
        candidate_us=candidate_us,
        anchor_us=anchor_us,
        candidate_time_s=candidate_time_s,
        anchor_time_s=anchor_time_s,
        active_bytes_per_step=active_bytes_per_step,
        candidate_tok_s=candidate_tok_s,
        tokens_per_step=tokens_per_step,
    )

    if ceiling is None or ach is None:
        why = (
            "unknown lane ceiling"
            if ceiling is None
            else f"non-bandwidth or missing traffic inputs ({deriv})"
        )
        return RooflineCheck(
            status=STATUS_NOT_APPLICABLE,
            hold=False,
            rejected=False,
            requires_recheck=(),
            lane=canonical_lane or lane,
            ceiling_gbps=ceiling,
            ceiling_source=source,
            achieved_gbps=ach,
            baseline_gbps=resolved_base,
            speedup_ratio=resolved_spd,
            utilization_ratio=None,
            derivation=deriv,
            reason=f"roofline tripwire not applicable: {why}",
            census_sha256=loaded.census_sha256,
        )

    util = ach / ceiling
    if ach > ceiling:
        return RooflineCheck(
            status=STATUS_SUSPECT,
            hold=True,
            rejected=False,
            requires_recheck=SUSPECT_REQUIRED_RECHECKS,
            lane=canonical_lane,
            ceiling_gbps=ceiling,
            ceiling_source=source,
            achieved_gbps=ach,
            baseline_gbps=resolved_base,
            speedup_ratio=resolved_spd,
            utilization_ratio=util,
            derivation=deriv,
            reason=(
                f"SUSPECT HOLD (never reject): implied {ach:.2f} GB/s exceeds "
                f"{canonical_lane} ceiling {ceiling:.1f} GB/s ({util * 100.0:.1f}% of ceiling, "
                f"via {deriv}); hold for correctness and residency re-check"
            ),
            census_sha256=loaded.census_sha256,
        )

    return RooflineCheck(
        status=STATUS_PLAUSIBLE,
        hold=False,
        rejected=False,
        requires_recheck=(),
        lane=canonical_lane,
        ceiling_gbps=ceiling,
        ceiling_source=source,
        achieved_gbps=ach,
        baseline_gbps=resolved_base,
        speedup_ratio=resolved_spd,
        utilization_ratio=util,
        derivation=deriv,
        reason=(
            f"plausible: implied {ach:.2f} GB/s <= {canonical_lane} ceiling "
            f"{ceiling:.1f} GB/s ({util * 100.0:.1f}% of ceiling, via {deriv})"
        ),
        census_sha256=loaded.census_sha256,
    )


def screen_keep_candidate(
    candidate: Mapping[str, Any] | None,
    *,
    census_path: Path | str | None = None,
    ceilings: CensusCeilings | None = None,
) -> RooflineCheck:
    """Screen a candidate mapping (op-win dict or keep payload) against the roofline."""
    if not isinstance(candidate, Mapping):
        return check_roofline_plausibility(census_path=census_path, ceilings=ceilings)
    speedup = candidate.get("speedup_ratio")
    if speedup is None:
        speedup = candidate.get("ratio")
    return check_roofline_plausibility(
        lane=candidate.get("lane") or candidate.get("backend"),
        op_name=candidate.get("op_name") or candidate.get("op"),
        op_path=candidate.get("op_path"),
        achieved_gbps=candidate.get("achieved_gbps"),
        baseline_gbps=candidate.get("baseline_gbps"),
        speedup_ratio=speedup,
        effect_fraction=candidate.get("effect_fraction"),
        bytes_per_op=candidate.get("bytes_per_op"),
        candidate_us=candidate.get("candidate_us"),
        anchor_us=candidate.get("anchor_us"),
        candidate_time_s=candidate.get("candidate_time_s"),
        anchor_time_s=candidate.get("anchor_time_s"),
        active_bytes_per_step=candidate.get("active_bytes_per_step"),
        candidate_tok_s=candidate.get("candidate_tok_s"),
        tokens_per_step=candidate.get("tokens_per_step", 1.0),
        ceiling_gbps_override=candidate.get("ceiling_gbps"),
        census_path=census_path,
        ceilings=ceilings,
    )


def has_roofline_inputs(op: Mapping[str, Any] | None) -> bool:
    """Return True if an op dict supplies bandwidth metadata for roofline screening."""
    if not isinstance(op, Mapping):
        return False
    bw_keys = (
        "achieved_gbps",
        "baseline_gbps",
        "bytes_per_op",
        "active_bytes_per_step",
    )
    return any(op.get(k) is not None for k in bw_keys)


def is_suspect_verdict(roofline: Any) -> tuple[bool, str, dict[str, Any] | None]:
    """Normalize a RooflineCheck, gates.Verdict, or dict into `(is_suspect, reason, detail)`."""
    if roofline is None:
        return False, "", None
    if isinstance(roofline, RooflineCheck):
        return roofline.status == STATUS_SUSPECT, roofline.reason, roofline.to_dict()
    if hasattr(roofline, "gate") and hasattr(roofline, "reason") and hasattr(roofline, "passed"):
        is_sus = (
            getattr(roofline, "gate", None) == ROOFLINE_GATE_NAME
            and not bool(getattr(roofline, "passed", True))
            and str(getattr(roofline, "reason", "")).upper() == STATUS_SUSPECT
        )
        detail_str = str(getattr(roofline, "detail", "") or getattr(roofline, "reason", ""))
        return is_sus, detail_str, roofline.to_dict() if hasattr(roofline, "to_dict") else None
    if isinstance(roofline, Mapping):
        status = str(roofline.get("status", "")).upper()
        reason_field = str(roofline.get("reason", "")).upper()
        is_sus = status == STATUS_SUSPECT or reason_field == STATUS_SUSPECT or bool(
            roofline.get("hold") is True and roofline.get("rejected") is False
        )
        msg = str(roofline.get("detail") or roofline.get("reason") or "SUSPECT roofline hold")
        return is_sus, msg, dict(roofline)
    return False, "", None
