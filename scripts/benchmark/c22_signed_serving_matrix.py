#!/usr/bin/env python3
"""C22-SIGNED-SERVING-MATRIX: offline reconciliation of the signed C22 np x ctx-depth serving matrix.

Brief: handoffs/active/briefs/C22-SIGNED-SERVING-MATRIX.md
Sources: artifacts/analysis/v11-campaign-checks-20261128/README.md (matrix scope),
         artifacts/operator/ratify_c22_champion_20261126.json (signed stores / decisions),
         configs/np_ctx_depth_matrix/c22_matrix{,.plan}.json (signed driver config + plan),
         scripts/benchmark/np_ctx_depth_matrix.py (the native driver; this tool never launches it).

Reconciles the five model/device grids into the signed cell universe
    99 eligible shapes x 3 comparison arms (INCUMBENT, C21, C22) = 297 grid cells
  + 25 np1 INCUMBENT2 (A/A) repeats
  + 40-visit A3B GPU np4/1k resolution design (10 ABBA blocks x 4 arms)
  = 362 timed cells, plus the planned capacity skip (27B np8 x 100k) retained as an explicit outcome.
Reuses only evidence rows (schema epyc.np_ctx_depth_matrix.v1) whose seal verifies and whose server, arm store,
store manifest, kv mode and decode length match the signed config; everything else is retained with a reason.
Emits the explicit remaining-cell manifest (resource order: A3B GPU resolution first, remaining GPU, then CPU) and
a paired-resolution reducer (paired 95% t-CI over ln(arm/INCUMBENT), 2% A/A guard, futility look at block 5).

Zero live inference: --dry-run and --reconcile-existing only read files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

SCHEMA = "epyc.c22_signed_serving_matrix_prep.v1"
TASK_ID = "C22-SIGNED-SERVING-MATRIX"
ROW_SCHEMA = "epyc.np_ctx_depth_matrix.v1"
RESEARCH_ROOT = Path(__file__).resolve().parents[2]
CONFIG = RESEARCH_ROOT / "configs/np_ctx_depth_matrix/c22_matrix.json"
PLAN = RESEARCH_ROOT / "configs/np_ctx_depth_matrix/c22_matrix.plan.json"
RATIFY = Path("/workspace/artifacts/operator/ratify_c22_champion_20261126.json")
README = Path("/workspace/artifacts/analysis/v11-campaign-checks-20261128/README.md")
DEFAULT_EVIDENCE_ROOTS = (Path("/mnt/raid0/llm/tmp/v11-native-matrix-packet-20261128"),
                          Path("/mnt/raid0/llm/tmp/codex-v11-campaign-matrix-20261128"))

COMPARISON_ARMS = ("INCUMBENT", "C21", "C22")
AA_ARM = "INCUMBENT2"
SIGNED_EXPECT = {"eligible_shapes_per_arm": 99, "grid_cells": 297, "aa_np1_cells": 25, "resolution_visits": 40,
                 "timed_cells": 362, "capacity_skips": 1, "servers": 5}
GPU_ORDER = ("a3b_gpu", "27b_gpu")  # README: A3B GPU resolution first, then remaining GPU rows
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
DEPTH_TOKENS = {"1k": 1024, "8k": 8192, "32k": 32768, "64k": 65536, "100k": 102400}


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def verify_row(row: dict) -> bool:
    body = {k: v for k, v in row.items() if k != "row_sha256"}
    return hashlib.sha256(canon(body).encode()).hexdigest() == row.get("row_sha256")


def block_order(arms: list[str], b: int) -> list[str]:
    """Identical to np_ctx_depth_matrix.block_order (ABBA-style rotation)."""
    k = b // 2 % len(arms)
    o = arms[k:] + arms[:k]
    return o if b % 2 == 0 else list(reversed(o))


def server_n_predict(server: dict, grid_n_predict: int) -> int:
    """Mirror of np_ctx_depth_matrix.server_n_predict: decode length per step for >= decode_s_target seconds."""
    tgt = server.get("decode_s_target")
    if not tgt:
        return grid_n_predict
    return max(grid_n_predict, int(math.ceil(float(tgt) * float(server["decode_tok_s_prior"]) / 64.0) * 64))


# ------------------------------------------------------------------------------------------------ universe
def cell_id(kind, server, arm, np_, depth, block=None) -> str:
    return f"{kind}:{server}:{arm}:np{np_}:{depth}" + ("" if block is None else f":b{block}")


def expected_universe(config: dict, plan: dict) -> dict:
    """All signed cells keyed by id, plus capacity-skip outcomes, per the plan's PLANNED/SKIPPED_CAPACITY status."""
    servers = {s["id"]: s for s in config["servers"]}
    plans = {p["server"]: p for p in plan["servers"]}
    cells, skips, shapes = {}, [], {}
    for sid, server in servers.items():
        splan = plans[sid]
        planned = [c for c in splan["cells"] if c["status"] == "PLANNED"]
        shapes[sid] = len(planned)
        kv_by_np = {launch["np"]: launch["kv_mode"] for launch in splan["launches"]}
        n_pred = splan.get("n_predict") or server_n_predict(server, config["grid"]["n_predict"])
        for c in splan["cells"]:
            if c["status"] != "PLANNED":
                for arm in COMPARISON_ARMS + ((AA_ARM,) if c["np"] == 1 else ()):
                    skips.append({"id": cell_id("plan", sid, arm, c["np"], c["depth"]), "server": sid, "arm": arm,
                                  "np": c["np"], "depth": c["depth"], "status": c["status"],
                                  "kv_gib_at_depth": c.get("kv_gib_at_depth"), "kv_budget_gib": c.get("kv_budget_gib")})
                continue
            for arm in COMPARISON_ARMS + ((AA_ARM,) if c["np"] == 1 else ()):
                cells[cell_id("grid", sid, arm, c["np"], c["depth"])] = {
                    "kind": "grid", "server": sid, "device": server["device"], "arm": arm, "np": c["np"],
                    "depth": c["depth"], "block": None, "kv_mode": kv_by_np.get(c["np"]), "n_predict": n_pred,
                    "store": server["arms"][arm]["store"], "store_manifest_sha256": server["arms"][arm]["manifest_sha256"]}
        for rep in server.get("repeat_cells", ()):
            np_, depth = rep["np"], rep["depth"]
            kv = (server.get("kv_mode_by_np", {}).get(str(np_)) or server.get("kv_mode_by_np", {}).get("default")
                  or {}).get("mode")
            for block in range(rep["blocks"]):
                for arm in block_order(list(server["arms"]), block):
                    cells[cell_id("repeat", sid, arm, np_, depth, block)] = {
                        "kind": "repeat", "server": sid, "device": server["device"], "arm": arm, "np": np_,
                        "depth": depth, "block": block, "kv_mode": kv, "n_predict": rep["n_predict"],
                        "store": server["arms"][arm]["store"],
                        "store_manifest_sha256": server["arms"][arm]["manifest_sha256"], "look": rep["look"],
                        "aa_max": rep.get("aa_max", 0.02)}
    return {"cells": cells, "capacity_skips": skips, "shapes_per_server": shapes}


def reconcile_counts(universe: dict) -> dict:
    cells = universe["cells"].values()
    grid = [c for c in cells if c["kind"] == "grid"]
    per_arm = {arm: sum(1 for c in grid if c["arm"] == arm) for arm in COMPARISON_ARMS + (AA_ARM,)}
    counts = {
        "servers": len(universe["shapes_per_server"]),
        "shapes_per_server": universe["shapes_per_server"],
        "eligible_shapes_per_arm": per_arm["C22"],
        "per_arm_grid_cells": per_arm,
        "grid_cells": sum(per_arm[a] for a in COMPARISON_ARMS),
        "aa_np1_cells": per_arm[AA_ARM],
        "resolution_visits": sum(1 for c in cells if c["kind"] == "repeat"),
        "capacity_skips": len({(s["server"], s["np"], s["depth"]) for s in universe["capacity_skips"]}),
    }
    counts["timed_cells"] = counts["grid_cells"] + counts["aa_np1_cells"] + counts["resolution_visits"]
    counts["matches_signed_plan"] = all(counts[k] == v for k, v in SIGNED_EXPECT.items())
    counts["mismatches"] = {k: {"expected": v, "got": counts[k]} for k, v in SIGNED_EXPECT.items() if counts[k] != v}
    return counts


# ------------------------------------------------------------------------------------------------ evidence reuse
def find_captures(roots, max_depth: int = 6) -> list[Path]:
    found = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if len(Path(dirpath).parts) - base >= max_depth:
                dirnames[:] = []
            if "capture.jsonl" in filenames:
                found.append(Path(dirpath) / "capture.jsonl")
    return sorted(found)


def row_cell_id(row: dict) -> str:
    kind = row.get("kind", "grid")
    return cell_id(kind, row.get("server"), row.get("arm"), row.get("np"), row.get("depth"), row.get("block"))


def scope_mismatch(row: dict, cell: dict, min_decode_s: float) -> str | None:
    for key in ("store", "store_manifest_sha256", "kv_mode", "n_predict"):
        if row.get(key) != cell[key]:
            return f"{key} {row.get(key)!r} != signed {cell[key]!r}"
    if row.get("status") == "MEASURED":
        if cell["device"] == "gpu" and not (row.get("runtime") or {}).get("during"):
            return "no own-PID GPU residency sample during the cell"
        if (row.get("min_decode_s") or 0) < min_decode_s:
            return f"min_decode_s {row.get('min_decode_s')} < {min_decode_s}"
    return None


def reconcile_evidence(universe: dict, captures: list[Path], config: dict) -> dict:
    """Classify every universe cell as REUSED_MEASURED, EXPLICIT_OUTCOME, or REMAINING; retain rejected rows."""
    servers = {s["id"]: s for s in config["servers"]}
    reused, outcomes, rejected, scanned = {}, {}, [], []
    for path in captures:
        n_rows = 0
        try:
            lines = path.read_text().splitlines()
        except OSError as error:
            rejected.append({"path": str(path), "reason": f"unreadable: {error}"})
            continue
        for lineno, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rejected.append({"path": str(path), "line": lineno, "reason": "not json"})
                continue
            if row.get("schema") != ROW_SCHEMA:
                continue  # other capture schemas are out of scope, not evidence
            n_rows += 1
            where = {"path": str(path), "line": lineno, "cell": row_cell_id(row)}
            if not verify_row(row):
                rejected.append({**where, "reason": "row seal mismatch"})
                continue
            if row.get("kind") == "plan":
                continue  # plan rows restate capacity skips already in the universe
            cell = universe["cells"].get(where["cell"])
            if cell is None:
                rejected.append({**where, "reason": "cell outside the signed universe"})
                continue
            target = servers[cell["server"]].get("decode_s_target", 75)
            why = scope_mismatch(row, cell, target)
            if why:
                rejected.append({**where, "reason": f"scope: {why}"})
                continue
            entry = {**where, "status": row.get("status"), "run_sha256": row.get("run_sha256"),
                     "row_sha256": row.get("row_sha256"),
                     "decode_tok_s_aggregate": row.get("decode_tok_s_aggregate")}
            if row.get("status") == "MEASURED":
                if where["cell"] in reused:
                    rejected.append({**where, "reason": "duplicate measured cell (first kept)"})
                    continue
                reused[where["cell"]] = entry
                outcomes.pop(where["cell"], None)
            elif where["cell"] not in reused:
                outcomes[where["cell"]] = entry
        scanned.append({"path": str(path), "matrix_rows": n_rows})
    remaining = [cid for cid in universe["cells"] if cid not in reused and cid not in outcomes]
    return {"captures_scanned": scanned, "reused_measured": reused, "explicit_outcomes": outcomes,
            "rejected_rows": rejected, "remaining_ids": remaining}


# ------------------------------------------------------------------------------------------------ manifest
def remaining_manifest(universe: dict, evidence: dict, config: dict) -> list[dict]:
    """Ordered native work: A3B GPU resolution, remaining GPU grids, then CPU grids (README resource order)."""
    servers = {s["id"]: s for s in config["servers"]}
    remaining = [universe["cells"][cid] | {"id": cid} for cid in evidence["remaining_ids"]]
    cpu = [s for s in servers if servers[s]["device"] == "cpu"]

    def stage_of(c):
        if c["kind"] == "repeat":
            return 0, "a3b_gpu_resolution"
        if c["device"] == "gpu":
            return 1 + GPU_ORDER.index(c["server"]) if c["server"] in GPU_ORDER else 3, f"{c['server']}_grid"
        return 10 + cpu.index(c["server"]), f"{c['server']}_grid"

    stages: dict[tuple, dict] = {}
    for c in remaining:
        order, name = stage_of(c)
        st = stages.setdefault((order, name), {
            "stage": name, "server": c["server"], "device": c["device"], "kind": c["kind"],
            "placement": servers[c["server"]].get("placement"),
            "driver_command": ("python3 scripts/benchmark/np_ctx_depth_matrix.py run --config "
                               f"configs/np_ctx_depth_matrix/c22_matrix.json --server {c['server']} --out <capture> "
                               "--input-pins <pins> --input-pins-sha256 <sha> --host-health <hh> "
                               "--host-health-sha256 <sha>" + (" --resolution-only" if c["kind"] == "repeat" else "")),
            "cells": []})
        st["cells"].append({k: c[k] for k in ("id", "arm", "np", "depth", "block", "kv_mode", "n_predict")})
    out = []
    for (_, _), st in sorted(stages.items()):
        st["n_cells"] = len(st["cells"])
        out.append(st)
    return out


# ------------------------------------------------------------------------------------------------ paired resolution
def paired_resolution(rows: list[dict], np_: int = 4, depth: str = "1k", metric: str = "decode_tok_s_aggregate",
                      base: str = "INCUMBENT", aa: str = AA_ARM, look: int = 5, aa_max: float = 0.02) -> dict:
    """Paired 95% t-CI over blocks of ln(arm/base); A/A guard on |aa/base - 1| <= aa_max; futility at `look`.

    Semantics match np_ctx_depth_matrix.resolve so a reduction here equals the driver's terminal RESULT.
    """
    rs = [r for r in rows if r.get("kind") == "repeat" and r.get("np") == np_ and r.get("depth") == depth
          and r.get("status") == "MEASURED"]
    blocks = sorted({r["block"] for r in rs})
    val = {(r["block"], r["arm"]): r.get(metric) for r in rs}
    out = {"np": np_, "depth": depth, "metric": metric, "blocks": len(blocks), "arms": {}}
    for arm in sorted({r["arm"] for r in rs} - {base}):
        lr = [math.log(val[(b, arm)] / val[(b, base)]) for b in blocks if val.get((b, arm)) and val.get((b, base))]
        n = len(lr)
        if n < 2:
            out["arms"][arm] = {"n": n}
            continue
        mu = sum(lr) / n
        sd = (sum((x - mu) ** 2 for x in lr) / (n - 1)) ** 0.5
        h = T95.get(n - 1, 1.96) * sd / n ** 0.5
        out["arms"][arm] = {"n": n, "ratio": math.exp(mu), "ci95": [math.exp(mu - h), math.exp(mu + h)]}
    g = out["arms"].get(aa, {})
    out["aa_ok"] = bool(g.get("ratio")) and abs(g["ratio"] - 1) <= aa_max
    if len(blocks) >= look:
        out["futility_look"] = {a: ("decided" if v.get("ci95") and (v["ci95"][0] > 1 or v["ci95"][1] < 1) else "open")
                                for a, v in out["arms"].items() if a != aa}
    if not out["aa_ok"] and len(blocks) >= look:
        out["verdict"] = "FUTILITY_HARNESS_AA"
    elif len(blocks) < 2:
        out["verdict"] = "INSUFFICIENT_BLOCKS"
    else:
        c22 = out["arms"].get("C22", {})
        ci = c22.get("ci95")
        out["verdict"] = ("OPEN" if not ci else "C22_FASTER" if ci[0] > 1 else "C22_SLOWER" if ci[1] < 1
                          else "NO_DIFFERENCE_RESOLVED" if ci[1] - ci[0] <= 2 * aa_max else "OPEN")
    return out


def synthetic_resolution_rows(ratios: dict, blocks: int = 10, base_tok_s: float = 47.0, jitter: float = 0.004):
    """Deterministic fixture rows (no inference) for the resolution reducer self-test."""
    rows = []
    for b in range(blocks):
        wobble = 1 + jitter * ((b * 7) % 5 - 2)
        for arm in block_order(["INCUMBENT", AA_ARM, "C21", "C22"], b):
            rows.append({"kind": "repeat", "np": 4, "depth": "1k", "block": b, "arm": arm, "status": "MEASURED",
                         "decode_tok_s_aggregate": base_tok_s * ratios.get(arm, 1.0) * (wobble if arm != "INCUMBENT"
                                                                                          else 1.0)})
    return rows


def self_test() -> dict:
    cases = {
        "c22_slower_aa_clean": ({"INCUMBENT2": 1.0, "C21": 0.958, "C22": 0.966}, "C22_SLOWER"),
        "aa_guard_trips": ({"INCUMBENT2": 1.028, "C21": 0.958, "C22": 0.966}, "FUTILITY_HARNESS_AA"),
        "c22_faster": ({"INCUMBENT2": 1.0, "C21": 1.0, "C22": 1.05}, "C22_FASTER"),
    }
    out = {}
    for name, (ratios, expected) in cases.items():
        got = paired_resolution(synthetic_resolution_rows(ratios))["verdict"]
        out[name] = {"expected": expected, "got": got, "ok": got == expected}
    two = paired_resolution(synthetic_resolution_rows({"C22": 0.97}, blocks=1))["verdict"]
    out["one_block_insufficient"] = {"expected": "INSUFFICIENT_BLOCKS", "got": two, "ok": two == "INSUFFICIENT_BLOCKS"}
    return out


# ------------------------------------------------------------------------------------------------ receipt
def build_receipt(config_path: Path, plan_path: Path, roots, *, reconcile_existing: bool) -> dict:
    config = json.loads(config_path.read_text())
    plan = json.loads(plan_path.read_text())
    universe = expected_universe(config, plan)
    counts = reconcile_counts(universe)
    captures = find_captures(roots) if reconcile_existing else []
    evidence = reconcile_evidence(universe, captures, config)
    manifest = remaining_manifest(universe, evidence, config)
    measured_rows = []  # resolution rows reusable for the reducer
    for path in captures:
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("schema") == ROW_SCHEMA and row_cell_id(row) in evidence["reused_measured"]:
                measured_rows.append(row)
    resolutions = [paired_resolution(measured_rows, rep["np"], rep["depth"], look=rep["look"],
                                     aa_max=rep.get("aa_max", 0.02)) | {"server": s["id"]}
                   for s in config["servers"] for rep in s.get("repeat_cells", ())]
    ratify = json.loads(RATIFY.read_text()) if RATIFY.exists() else {}
    st = self_test()
    per_server = {}
    for sid in universe["shapes_per_server"]:
        ids = [cid for cid, c in universe["cells"].items() if c["server"] == sid]
        per_server[sid] = {"cells": len(ids),
                           "reused": sum(cid in evidence["reused_measured"] for cid in ids),
                           "explicit_outcomes": sum(cid in evidence["explicit_outcomes"] for cid in ids),
                           "remaining": sum(cid in set(evidence["remaining_ids"]) for cid in ids),
                           "estimate_h_prior": next((p.get("estimate_h") for p in plan["servers"]
                                                     if p["server"] == sid), None)}
    return {
        "schema": SCHEMA, "task_id": TASK_ID,
        "status": "PREP_COMPLETE_READY_TO_RUN" if counts["matches_signed_plan"] and all(
            v["ok"] for v in st.values()) else "PREP_BLOCKED",
        "brief_ref": "handoffs/active/briefs/C22-SIGNED-SERVING-MATRIX.md",
        "harness": "scripts/benchmark/c22_signed_serving_matrix.py",
        "tests": "tests/test_c22_signed_serving_matrix.py",
        "execution_constraints": {"live_inference": False, "gpu": False, "llama_cpp_build": False},
        "sources": {
            "config": {"path": str(config_path), "sha256": file_sha256(config_path)},
            "plan": {"path": str(plan_path), "sha256": file_sha256(plan_path)},
            "ratification": {"path": str(RATIFY), "sha256": file_sha256(RATIFY),
                             "gate_id": ratify.get("gate_id"), "status": ratify.get("status"),
                             "matrix_driver_commit": (ratify.get("post_reboot_plan") or {}).get("matrix_driver_commit")},
            "readme": {"path": str(README), "sha256": file_sha256(README)},
        },
        "signed_stores_match_config": {
            dev: all(s["arms"]["C22"]["store"] == (ratify.get("stores") or {}).get(dev, {}).get("path")
                     for s in config["servers"] if s["device"] == dev) if ratify else None
            for dev in ("cpu", "gpu")},
        "reconciliation": counts,
        "capacity_skips": universe["capacity_skips"],
        "evidence": {
            "mode": "reconcile-existing" if reconcile_existing else "dry-run (no evidence scan)",
            "roots": [str(r) for r in roots] if reconcile_existing else [],
            "captures_scanned": evidence["captures_scanned"],
            "reused_measured": len(evidence["reused_measured"]),
            "explicit_outcomes": len(evidence["explicit_outcomes"]),
            "rejected_rows": len(evidence["rejected_rows"]),
            "rejected_examples": evidence["rejected_rows"][:20],
            "remaining": len(evidence["remaining_ids"]),
            "per_server": per_server,
        },
        "remaining_manifest": manifest,
        "paired_resolution": resolutions,
        "resolution_reducer_self_test": st,
        "stopping_contract": {"min_decode_s_per_cell": 75, "aa_max": 0.02, "resolution_look_block": 5,
                              "resolution_blocks": 10, "ci": "paired 95% t over ln(arm/INCUMBENT)",
                              "explicit_states": ["SKIPPED_CAPACITY", "STOPPED_STEP_CAP", "STOPPED_AFTER_UNSCORED",
                                                  "ERRORS", "SHORT_DECODE", "FUTILITY_HARNESS_AA"]},
        "run_preconditions": ["candidate bound after N10 + host-depth decisions (README); C22 is the named arm",
                              "prepare-inputs input pins + host-health receipt with current boot id",
                              "exclusive MI210 window for GPU stages; CPU stages after GPU queue drains"],
        "non_goals": ["production promotion", "frozen kernel changes", "new performance searches",
                      "threshold amendments"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="reconcile universe + reducer self-test, no scan")
    mode.add_argument("--reconcile-existing", action="store_true", help="also scan evidence roots for reusable rows")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--evidence-root", type=Path, action="append")
    ap.add_argument("--emit", type=Path)
    a = ap.parse_args(argv)
    roots = a.evidence_root or list(DEFAULT_EVIDENCE_ROOTS)
    receipt = build_receipt(a.config, a.plan, roots, reconcile_existing=a.reconcile_existing)
    if a.emit:
        a.emit.write_text(json.dumps(receipt, indent=2) + "\n")
    ev = receipt["evidence"]
    print(json.dumps({"status": receipt["status"], "reconciliation": receipt["reconciliation"],
                      "reused": ev["reused_measured"], "explicit_outcomes": ev["explicit_outcomes"],
                      "rejected": ev["rejected_rows"], "remaining": ev["remaining"],
                      "stages": [(s["stage"], s["n_cells"]) for s in receipt["remaining_manifest"]]}, indent=2))
    return 0 if receipt["status"] == "PREP_COMPLETE_READY_TO_RUN" else 1


if __name__ == "__main__":
    sys.exit(main())
