#!/usr/bin/env python3
"""CAPACITY-CURVE & CAPACITY-FIT on E22 (post-2026-11-29, DDR5-5600) receipts. Zero inference.

Handoff: numa-placement-and-contention.md boxes (2) "Per-role capacity curve" and
"Fit per role x shape". Model form (same as capacity_curve_fit.py, INF-45):

    log y = a + b*log(np) - c*d - e*(np - 1)*d        y = aggregate decode tok/s, d = depth/1000

``e`` is the np x depth interaction. Only columns identifiable from the measured points of a
role x shape are fitted; the rest are reported as NOT_IDENTIFIABLE (never imputed).
Measured points are kept verbatim as attestation; missing cells of the decision grid
np {1,2,4,8} x depth {short,16k,32k} are listed explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = "epyc.capacity_curve_and_fit.e22.v1"
ERA = "E22-cpu-membw-ddr5-5600-20261129"
ERA_START = "2026-11-29"
DATA = Path(__file__).resolve().parents[2] / "data" / "c26-campaign-20261130"
OUT = DATA / "CAPACITY-CURVE-AND-FIT-E22.json"
GRID_NP = (1, 2, 4, 8)
GRID_DEPTH = {"short": (0, 4096), "16k": (12288, 20480), "32k": (28672, 36864)}
DEPTH_BIN = 4096.0  # tokens; depth differences below this are noise, not an axis
COLS = ("a", "b", "c", "e")  # intercept, log(np), -d, -(np-1)*d


# --------------------------------------------------------------------------- fit core
def design(np_: np.ndarray, d_tok: np.ndarray) -> np.ndarray:
    d = np.asarray(d_tok, float) / 1000.0
    n = np.asarray(np_, float)
    return np.column_stack([np.ones_like(n), np.log(n), -d, -(n - 1.0) * d])


def ols(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS with standard errors; returns coef, se, t, r2, dof."""
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    n, p = x.shape
    dof = n - p
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    if dof > 0:
        sigma2 = ss_res / dof
        cov = sigma2 * np.linalg.pinv(x.T @ x)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    else:
        se = np.full(p, float("nan"))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = coef / se
    return {"coef": coef, "se": se, "t": t, "r2": r2, "dof": dof, "resid": resid}


def identifiable_columns(x: np.ndarray, tol: float = 1e-9) -> list[int]:
    """Greedy rank-revealing column selection (keeps column order priority)."""
    keep: list[int] = []
    for j in range(x.shape[1]):
        trial = x[:, keep + [j]]
        if np.linalg.matrix_rank(trial, tol=tol * max(1.0, np.abs(trial).max())) == len(keep) + 1:
            keep.append(j)
    return keep


def loo_rel_errors(x: np.ndarray, y_log: np.ndarray) -> list[float] | None:
    n, p = x.shape
    if n - 1 < p:
        return None
    errs = []
    for i in range(n):
        m = np.arange(n) != i
        coef, *_ = np.linalg.lstsq(x[m], y_log[m], rcond=None)
        errs.append(float(abs(math.exp(x[i] @ coef) / math.exp(y_log[i]) - 1.0)))
    return errs


def fit_role(points: list[dict]) -> dict:
    nps = np.array([p["np"] for p in points], float)
    ds = np.array([p["depth_tokens"] for p in points], float)
    y = np.array([p["agg_tps"] for p in points], float)
    full = design(nps, ds)
    keep = identifiable_columns(full)
    # Physical identifiability: depth effect needs >=2 depth bins; the interaction needs np>1
    # observed at >=2 depth bins (otherwise e only aliases pure-np curvature).
    bins = np.floor(ds / DEPTH_BIN)
    if len(set(bins)) < 2:
        keep = [j for j in keep if COLS[j] not in ("c", "e")]
    elif len(set(bins[nps > 1])) < 2:
        keep = [j for j in keep if COLS[j] != "e"]
    x = full[:, keep]
    res = ols(x, np.log(y))
    pred = np.exp(x @ res["coef"])
    rel = pred / y - 1.0
    loo = loo_rel_errors(x, np.log(y))
    coefs = {COLS[j]: float(res["coef"][k]) for k, j in enumerate(keep)}
    ses = {COLS[j]: float(res["se"][k]) for k, j in enumerate(keep)}
    e_idx = COLS.index("e")
    if e_idx not in keep:
        verdict = "NOT_IDENTIFIABLE"
    elif res["dof"] <= 0:
        verdict = "SATURATED_NO_DOF"
    else:
        tval = abs(res["t"][keep.index(e_idx)])
        verdict = "MATERIAL" if tval >= 2.0 else "NOT_MATERIAL"
    return {
        "n_points": len(points),
        "fitted_params": [COLS[j] for j in keep],
        "not_identifiable_params": [c for j, c in enumerate(COLS) if j not in keep],
        "coefficients": coefs,
        "std_errors": ses,
        "dof": int(res["dof"]),
        "r2_log": None if math.isnan(res["r2"]) else round(res["r2"], 6),
        "max_abs_residual_pct": round(float(np.abs(rel).max()) * 100, 3),
        "residual_pct_per_point": [round(float(r) * 100, 3) for r in rel],
        "loo_max_abs_err_pct": None if loo is None else round(max(loo) * 100, 3),
        "loo_mean_abs_err_pct": None if loo is None else round(sum(loo) / len(loo) * 100, 3),
        "interaction_term_verdict": verdict,
        "accepted_residual_lt_3pct": bool(np.abs(rel).max() < 0.03) and res["dof"] > 0,
    }


def grid_coverage(points: list[dict]) -> dict:
    measured, missing = [], []
    for n in GRID_NP:
        for name, (lo, hi) in GRID_DEPTH.items():
            hit = [p for p in points if p["np"] == n and lo <= p["depth_tokens"] <= hi]
            (measured if hit else missing).append({"np": n, "depth": name})
    return {"measured_cells": measured, "missing_cells": missing}


# --------------------------------------------------------------------------- E22 extraction
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_e22(stamp: str | None, era: str | None) -> bool:
    if era:
        return era.startswith("E22")
    return bool(stamp) and stamp[:10] >= ERA_START


def extract_ds41f_np(path: Path) -> dict[str, list[dict]]:
    d = json.loads(path.read_text())
    if not _is_e22(d.get("timestamp"), d.get("era")):
        return {}
    out: dict[str, list[dict]] = {}
    for arm in d["arms"]:
        pts = []
        for key, r in arm["runs"].items():
            pn = r["prompt_n"]
            pts.append({"np": int(r["n_slots"]), "depth_tokens": round(sum(pn) / len(pn)),
                        "agg_tps": float(r["wall_agg_tps"]),
                        "source": f"{path.name}#arms[{arm['arm']}].runs.{key}.wall_agg_tps"})
        out[f"ds41f-cpu/96t/{arm['arm']}"] = sorted(pts, key=lambda p: p["np"])
    return out


def extract_g2conc(path: Path) -> dict[str, list[dict]]:
    d = json.loads(path.read_text())
    if not _is_e22(d.get("started"), d.get("era")):
        return {}
    out: dict[str, list[dict]] = {}
    for mode in ("nomtp", "mtp"):
        pts = []
        for key, r in d["runs"].items():
            if "throughput" not in r:
                continue
            if key == f"solo_np1_{mode}":
                n = 1
            elif key.startswith(f"c_np5-{mode}_c"):
                n = int(key.rsplit("_c", 1)[1])
            else:
                continue
            pn = sorted(x["timings"]["prompt_n"] for x in r["rows"] if "timings" in x)
            pts.append({"np": n, "depth_tokens": pn[len(pn) // 2],
                        "agg_tps": float(r["throughput"]["agg_tok_s"]),
                        "source": f"{path.name}#runs.{key}.throughput.agg_tok_s"})
        out[f"q38fn-cpu/48t-nodes23/{mode}"] = sorted(pts, key=lambda p: p["np"])
    return out


def extract_cdr_depth(path: Path) -> dict[str, list[dict]]:
    d = json.loads(path.read_text())
    if not _is_e22(d.get("timestamp_utc"), d.get("era")):
        return {}
    out: dict[str, list[dict]] = {}
    for fa, cells in d["depth_scaling_screen"].items():
        pts = []
        for dk, c in cells.items():
            q8 = c.get("q8_0") or {}
            if q8.get("status") == "OK":
                pts.append({"np": 1, "depth_tokens": int(dk[1:]), "agg_tps": float(q8["tg_tps"]),
                            "source": f"{path.name}#depth_scaling_screen.{fa}.{dk}.q8_0.tg_tps"})
        out[f"a3b-q8-cpu/24t-node1/{fa}-kvq8"] = sorted(pts, key=lambda p: p["depth_tokens"])
    return out


EXTRACTORS = {
    "c26_ds41f_purecpu_np_bench.json": extract_ds41f_np,
    "G2-CONC-V11-32A68F07A-Q38FN-48T.json": extract_g2conc,
    "CDR-A3B-Q4KV-32K-NODE1.json": extract_cdr_depth,
}
INSPECTED_NO_NP_DEPTH = {
    "S2-POST1129-NUMA-96T-Q38FN.json": "llama-bench np=1, d=0 placement A/B only (no np/depth axis)",
    "S2-POST1129-NUMA-96T-35B-A3B.json": "llama-bench np=1, d=0 placement A/B only",
    "INF70-TWOLINE.json": "derived roofline fit (not raw measurements); not re-used as points",
    "CPU-KV-WRR-NPS4-AB-48T-NODES23.json": "RSS A/B at np=4; decode tps is a sentinel (2e6), unusable",
}


def build(data_dir: Path = DATA) -> dict:
    sources, roles = [], {}
    for name, fn in EXTRACTORS.items():
        p = data_dir / name
        if not p.exists():
            sources.append({"file": name, "status": "MISSING"})
            continue
        got = fn(p)
        sources.append({"file": name, "sha256": _sha(p),
                        "status": "USED" if got else "EXCLUDED_ERA_FENCE", "roles": sorted(got)})
        roles.update(got)
    for name, why in INSPECTED_NO_NP_DEPTH.items():
        p = data_dir / name
        sources.append({"file": name, "status": "INSPECTED_NOT_USED", "reason": why,
                        "sha256": _sha(p) if p.exists() else None})
    fits = {}
    for role, pts in sorted(roles.items()):
        fits[role] = {"measured_points": pts, "fit": fit_role(pts), **grid_coverage(pts)}
    any_joint = any(len({p["np"] for p in r["measured_points"]}) > 1
                    and len({p["depth_tokens"] // DEPTH_BIN for p in r["measured_points"]}) > 1
                    for r in fits.values())
    return {
        "schema": SCHEMA,
        "era": ERA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "execution_mode": "offline_zero_inference",
        "model_form": "log y = a + b*log(np) - c*d - e*(np-1)*d ; d = depth/1000",
        "decision_grid": {"np": list(GRID_NP), "depth": list(GRID_DEPTH)},
        "sources": sources,
        "roles": fits,
        "verdict": {
            "capacity_curve": "INCOMPLETE_GRID" if any(r["missing_cells"] for r in fits.values())
            else "PASS",
            "capacity_fit_interaction": "MATERIAL_SOMEWHERE" if any(
                r["fit"]["interaction_term_verdict"] == "MATERIAL" for r in fits.values())
            else ("NOT_IDENTIFIABLE_NO_JOINT_NP_DEPTH_E22_DATA" if not any_joint
                  else "NOT_MATERIAL"),
            "note": "No E22 role x shape has np>1 measured at depth>=16k; interaction e and the "
                    "np=2 ~15k turnover cannot be tested until the E22 np x depth grid is run.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--output", type=Path, default=OUT)
    a = ap.parse_args(argv)
    rec = build(a.data_dir)
    a.output.write_text(json.dumps(rec, indent=2) + "\n")
    for role, r in rec["roles"].items():
        f = r["fit"]
        print(f"{role}: n={f['n_points']} params={f['fitted_params']} r2={f['r2_log']} "
              f"maxres={f['max_abs_residual_pct']}% loo={f['loo_max_abs_err_pct']} "
              f"e={f['interaction_term_verdict']} missing={len(r['missing_cells'])}/12")
    print(json.dumps(rec["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
