#!/usr/bin/env python3
"""Read-only ROCm clocks/power/thermal bracketing receipt (MI210, gfx90a).

Measurement hygiene only: captures `rocm-smi` snapshots before/after a run and
flags throttling vs MI210 spec floors. No GPU compute, no write/OC flags.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

SCHEMA = "epyc.rocm_clocks_receipt.v1"

MI210_MIN_MCLK_MHZ = 1550.0  # nominal 1600
MI210_MIN_SCLK_MHZ = 1500.0  # nominal peak 1700; only enforced when active
MI210_MIN_POWER_CAP_W = 290.0  # nominal 300
MI210_MAX_JUNCTION_TEMP_C = 95.0
MI210_MAX_MEMORY_TEMP_C = 95.0
DROP_FRACTION = 0.05
SCLK_DROP_FRACTION = 0.10

ROCM_SMI_CMD = ["rocm-smi", "--showclocks", "--showpower", "--showtemp", "--showmaxpower", "--json"]

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


class RocmClocksError(RuntimeError):
    """Raised (fail-closed) when clocks cannot be captured or parsed."""


@dataclass
class RocmClocksSnapshot:
    captured_at_utc: str
    card: str
    mclk_mhz: float
    sclk_mhz: float
    power_cap_w: float
    avg_power_w: float | None
    temp_edge_c: float | None
    temp_junction_c: float
    temp_memory_c: float
    raw_fields: dict[str, Any] = field(default_factory=dict)


def _num(value: Any) -> float | None:
    """Parse '(1600Mhz)', '1600 MHz', '48.0', 48 -> float; None if unparseable/non-finite."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        m = _NUM_RE.search(str(value))
        if not m:
            return None
        try:
            v = float(m.group(0))
        except ValueError:
            return None
    return v if math.isfinite(v) else None


def _first(fields: Mapping[str, Any], keys: list[str]) -> float | None:
    for k in keys:
        if k in fields:
            v = _num(fields[k])
            if v is not None:
                return v
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_rocm_smi_json(
    raw_json: str | Mapping[str, Any],
    *,
    card: str = "card0",
    captured_at_utc: str | None = None,
) -> RocmClocksSnapshot:
    if isinstance(raw_json, str):
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as e:
            raise RocmClocksError(f"invalid rocm-smi JSON: {e}") from e
    else:
        data = raw_json
    if not isinstance(data, Mapping) or card not in data or not isinstance(data[card], Mapping):
        raise RocmClocksError(f"card {card!r} missing from rocm-smi output")
    f: Mapping[str, Any] = data[card]

    mclk = _first(f, ["mclk clock speed:", "mclk clock speed"])
    sclk = _first(f, ["sclk clock speed:", "sclk clock speed"])
    cap = _first(f, ["Max Graphics Package Power (W)", "Power Cap (W)"])
    junction = _first(f, ["Temperature (Sensor junction) (C)"])
    memory = _first(f, ["Temperature (Sensor memory) (C)"])
    if memory is None:
        hbm = [
            v
            for k, raw in f.items()
            if re.fullmatch(r"Temperature \(Sensor HBM \d+\) \(C\)", k)
            for v in [_num(raw)]
            if v is not None
        ]
        memory = max(hbm) if hbm else None

    required = {
        "mclk_mhz": mclk,
        "sclk_mhz": sclk,
        "power_cap_w": cap,
        "temp_junction_c": junction,
        "temp_memory_c": memory,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise RocmClocksError(f"missing/unparseable required fields: {', '.join(missing)}")

    return RocmClocksSnapshot(
        captured_at_utc=captured_at_utc or _now(),
        card=card,
        mclk_mhz=mclk,  # type: ignore[arg-type]
        sclk_mhz=sclk,  # type: ignore[arg-type]
        power_cap_w=cap,  # type: ignore[arg-type]
        avg_power_w=_first(f, ["Average Graphics Package Power (W)", "Current Socket Graphics Package Power (W)"]),
        temp_edge_c=_first(f, ["Temperature (Sensor edge) (C)"]),
        temp_junction_c=junction,  # type: ignore[arg-type]
        temp_memory_c=memory,  # type: ignore[arg-type]
        raw_fields=dict(f),
    )


def capture_rocm_clocks(
    *,
    card: str = "card0",
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    timeout_s: float = 5.0,
) -> RocmClocksSnapshot:
    run = runner or subprocess.run
    try:
        proc = run(ROCM_SMI_CMD, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise RocmClocksError(f"rocm-smi timed out after {timeout_s}s") from e
    except OSError as e:
        raise RocmClocksError(f"rocm-smi could not run: {e}") from e
    if proc.returncode != 0:
        raise RocmClocksError(f"rocm-smi exit {proc.returncode}: {(proc.stderr or '').strip()[:200]}")
    return parse_rocm_smi_json(proc.stdout or "", card=card)


def evaluate_bracketing_clocks(
    pre: RocmClocksSnapshot,
    post: RocmClocksSnapshot,
    *,
    min_mclk_mhz: float = MI210_MIN_MCLK_MHZ,
    min_power_cap_w: float = MI210_MIN_POWER_CAP_W,
    max_junction_temp_c: float = MI210_MAX_JUNCTION_TEMP_C,
    max_memory_temp_c: float = MI210_MAX_MEMORY_TEMP_C,
    min_sclk_mhz: float = MI210_MIN_SCLK_MHZ,
    active_check: bool = False,
) -> dict[str, Any]:
    reasons: list[str] = []
    if pre.mclk_mhz < min_mclk_mhz or post.mclk_mhz < min_mclk_mhz:
        reasons.append("mclk_below_mi210_spec")
    if pre.power_cap_w < min_power_cap_w or post.power_cap_w < min_power_cap_w:
        reasons.append("power_cap_below_mi210_spec")
    if post.temp_junction_c >= max_junction_temp_c:
        reasons.append("junction_temp_throttling")
    if post.temp_memory_c >= max_memory_temp_c:
        reasons.append("memory_temp_throttling")
    if pre.mclk_mhz > 0 and (pre.mclk_mhz - post.mclk_mhz) / pre.mclk_mhz >= DROP_FRACTION:
        reasons.append("mclk_dropped_during_run")
    if pre.power_cap_w > 0 and (pre.power_cap_w - post.power_cap_w) / pre.power_cap_w >= DROP_FRACTION:
        reasons.append("power_cap_dropped_during_run")
    if active_check and post.sclk_mhz < min_sclk_mhz:
        reasons.append("sclk_below_mi210_spec")
    if pre.sclk_mhz > 0 and (pre.sclk_mhz - post.sclk_mhz) / pre.sclk_mhz >= SCLK_DROP_FRACTION:
        reasons.append("sclk_dropped_during_run")

    return {
        "schema": SCHEMA,
        "pre": asdict(pre),
        "post": asdict(post),
        "throttled": bool(reasons),
        "throttle_reasons": reasons,
        "deltas": {
            "mclk_mhz_delta": post.mclk_mhz - pre.mclk_mhz,
            "sclk_mhz_delta": post.sclk_mhz - pre.sclk_mhz,
            "power_cap_w_delta": post.power_cap_w - pre.power_cap_w,
            "temp_junction_c_delta": post.temp_junction_c - pre.temp_junction_c,
            "temp_memory_c_delta": post.temp_memory_c - pre.temp_memory_c,
        },
        "thresholds": {
            "min_mclk_mhz": min_mclk_mhz,
            "min_sclk_mhz": min_sclk_mhz,
            "min_power_cap_w": min_power_cap_w,
            "max_junction_temp_c": max_junction_temp_c,
            "max_memory_temp_c": max_memory_temp_c,
            "drop_fraction": DROP_FRACTION,
            "sclk_drop_fraction": SCLK_DROP_FRACTION,
            "active_check": active_check,
        },
    }


def attach_rocm_clocks_to_receipt(
    receipt: dict[str, Any], pre: RocmClocksSnapshot, post: RocmClocksSnapshot
) -> dict[str, Any]:
    receipt["rocm_clocks"] = evaluate_bracketing_clocks(pre, post)
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run-receipt", action="store_true", help="capture pre+post back-to-back, write receipt")
    ap.add_argument("--output", help="receipt JSON path")
    ap.add_argument("--card", default="card0")
    args = ap.parse_args(argv)
    if not args.dry_run_receipt:
        ap.error("--dry-run-receipt is required")
    if not args.output:
        ap.error("--output is required with --dry-run-receipt")
    try:
        pre = capture_rocm_clocks(card=args.card)
        post = capture_rocm_clocks(card=args.card)
    except RocmClocksError as e:
        print(f"FAIL-CLOSED: {e}", file=sys.stderr)
        return 1
    receipt = evaluate_bracketing_clocks(pre, post)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out} throttled={receipt['throttled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
