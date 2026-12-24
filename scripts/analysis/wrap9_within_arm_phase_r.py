#!/usr/bin/env python3
"""WRAP-9 part (a): within-arm Phase-R eviction-imbalance re-derivation (R_C1 vs R_C3).

Input: extracted INF-70 champion-3 window-3 evidence (runs/R_*_r{1,2,3}.{rows.jsonl,timeline}).
Arms are NEVER pooled for the main estimate; the pooled slope is reported only as a
Simpson's-paradox diagnostic. Deterministic, stdlib only.
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

FLOOR = 16
ARMS = ("R_C1", "R_C3")
EV = re.compile(r"\+(\d+)s try \d+ evict done")


def evict_s(timeline: Path) -> int:
    for line in timeline.read_text().splitlines():
        m = EV.search(line)
        if m:
            return int(m.group(1))
    raise ValueError(f"no evict line in {timeline}")


def round_tps(rows_path: Path) -> float:
    rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
    d = [r for r in rows if (r.get("pred_n") or 0) >= FLOOR and r.get("pred_ms")]
    return sum(r["pred_n"] for r in d) / (sum(r["pred_ms"] for r in d) / 1000.0)


def slope(xs, ys):
    mx, my = st.fmean(xs), st.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else None


def analyse(runs: Path) -> dict:
    rounds = {a: [] for a in ARMS}
    for a in ARMS:
        for i in (1, 2, 3):
            n = f"{a}_r{i}"
            rounds[a].append({"round": i, "evict_s": evict_s(runs / f"{n}.timeline"),
                              "tps": round(round_tps(runs / f"{n}.rows.jsonl"), 4)})
    arm = {}
    for a in ARMS:
        r = rounds[a]
        arm[a] = {"mean_evict_s": round(st.fmean(x["evict_s"] for x in r), 2),
                  "mean_tps": round(st.fmean(x["tps"] for x in r), 4),
                  "within_arm_slope_tps_per_evict_s": slope([x["evict_s"] for x in r], [x["tps"] for x in r]),
                  "n_rounds": len(r)}
    naive = arm["R_C3"]["mean_tps"] / arm["R_C1"]["mean_tps"]
    allr = [x for a in ARMS for x in rounds[a]]
    pooled = slope([x["evict_s"] for x in allr], [x["tps"] for x in allr])
    # comparable rounds = pristine-eviction (evict==0 s) rounds are unavailable for R_C1;
    # use nearest-evict matched pairs (greedy, one-to-one) and report the residual imbalance.
    c1, c3 = list(rounds["R_C1"]), list(rounds["R_C3"])
    pairs = []
    for x in sorted(c3, key=lambda z: z["evict_s"]):
        y = min(c1, key=lambda z: abs(z["evict_s"] - x["evict_s"]))
        c1.remove(y)
        pairs.append((y, x))
    pair_rows = [{"R_C1_round": y["round"], "R_C3_round": x["round"], "evict_gap_s": x["evict_s"] - y["evict_s"],
                  "ratio": round(x["tps"] / y["tps"], 4)} for y, x in pairs]
    matched = st.fmean(p["ratio"] for p in pair_rows)
    close = [p for p in pair_rows if abs(p["evict_gap_s"]) <= 30]
    # within-arm slope adjusted ratio: move each arm to common evict_s (grand mean of both arms)
    ev0 = st.fmean(x["evict_s"] for x in allr)
    adj = {}
    for a in ARMS:
        s = arm[a]["within_arm_slope_tps_per_evict_s"]
        adj[a] = arm[a]["mean_tps"] + (s or 0) * (ev0 - arm[a]["mean_evict_s"])
    adj_ratio = adj["R_C3"] / adj["R_C1"]
    return {
        "rounds": rounds, "arms": arm,
        "naive_arm_mean_ratio_R_C3_over_R_C1": round(naive, 4),
        "pooled_cross_arm_slope_DIAGNOSTIC_ONLY": pooled,
        "simpson_sign_inversion": (pooled is not None and all(
            (arm[a]["within_arm_slope_tps_per_evict_s"] or 0) * pooled < 0 for a in ARMS)),
        "within_arm_slopes_signs": {a: (arm[a]["within_arm_slope_tps_per_evict_s"] or 0) > 0 for a in ARMS},
        "matched_pairs": pair_rows,
        "matched_mean_ratio": round(matched, 4),
        "matched_close_pairs_le30s": close,
        "slope_adjusted_ratio_at_common_evict": round(adj_ratio, 4),
        "caveats": ["n=3 rounds per arm; within-arm slopes are descriptive, not significant",
                    "no pristine (0 s) R_C1 round exists; matching is nearest-evict, not exact",
                    "launch-order/contention confounds per AUDIT.md remain"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/wrap9-phase-r-within-arm-20261224"))
    a = ap.parse_args()
    res = analyse(a.runs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "RESULT.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
