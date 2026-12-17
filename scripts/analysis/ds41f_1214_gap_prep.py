#!/usr/bin/env python3
"""DS41F-1214 gap prep (48T vs 96T, plain vs DSpark, np sweep, MaxCrush, EXO quarantine).

100% offline: builds manifests/commands as data only, inspects files read-only,
never launches a server or contacts any port (including live :8074).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

TASK_ID = "DS41F-1214-GAP-96T-DSPARK-PREP-1"
MODEL = ("/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
         "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf")
LORA = ("/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/lora/"
        "DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf")
TEMPLATE = "/mnt/raid0/llm/models/chat-templates/deepseek-v41-flash-epyc-v1.jinja"
BINARY = "/mnt/raid0/llm/kernels/builds/cpu-20261215-ds41f1214-v13.1.1/bin/llama-server"
DSPARK_1017 = "/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf"
DSPARK_1214_PLACEHOLDER = "<UNBOUND:compatible-1214-DSpark-drafter.gguf>"
BENCH_PORT = 18099  # never 8074 (live)
PER_SLOT_CTX = 65536
NP_SWEEP = (1, 2, 4, 8, 16)
MIN_SOCKET_GBS = 420.0
DIMM_STOP_C = 80.0
HOST_ALARM_C = 85.0
DIMMS = ("A", "B", "C", "D", "E", "F")
HISTORICAL_1017 = (
    "c26_step35g_lid_recheck_ds41f.json",
    "c26_ds41f_post1129_recheck_59536262b_mmap.json",
)
QUARANTINE_STATUS = "QUARANTINED_STAGE1_UNVERIFIED"


# ---------------------------------------------------------------- commands
def build_command(arm: str, np_slots: int = 2, drafter: str | None = None) -> list[str]:
    """Offline launch command for arm '48T' or '96T'. taskset + numactl --interleave only."""
    if arm == "48T":
        pre = ["numactl", "--interleave=2,3", "taskset", "-c", "48-95"]
        threads = "48"
    elif arm == "96T":
        pre = ["numactl", "--interleave=all", "taskset", "-c", "0-95"]
        threads = "96"
    else:
        raise ValueError(f"unknown arm {arm!r}")
    cmd = pre + [
        BINARY, "-m", MODEL, "--lora", LORA, "--chat-template-file", TEMPLATE,
        "-t", threads, "-tb", threads, "-np", str(np_slots),
        "-c", str(np_slots * PER_SLOT_CTX), "-ctk", "q8_0", "-ctv", "q8_0",
        "--port", str(BENCH_PORT),
    ]
    if drafter:
        cmd += ["-md", drafter]
    return cmd


def arm_manifest(arm: str) -> dict:
    return {
        "arm": arm,
        "command": build_command(arm),
        "numa_policy": "interleave=2,3" if arm == "48T" else "interleave=all",
        "requires_region_lock": arm == "96T",
        "requires_preflight_membw_min_socket_gbs": MIN_SOCKET_GBS if arm == "96T" else None,
        "requires_e22_preflight": arm == "96T",
        "requires_dimm_thermal_guard": True,
        "executed": False,
    }


# ------------------------------------------------------------ DSpark guard
def validate_dspark_drafter(target_id: str, drafter_path: str) -> dict:
    """Fail-closed: only a drafter whose filename names the same target id passes."""
    name = os.path.basename(str(drafter_path or ""))
    res = {"target_id": target_id, "drafter_path": drafter_path, "ok": False, "reason": ""}
    if not target_id or not name:
        res["reason"] = "missing target_id or drafter_path"
        return res
    if "dspark" not in name.lower():
        res["reason"] = "not a DSpark drafter"
        return res
    ids = {t for t in ("1017", "1214") if t in name}
    if len(ids) != 1:
        res["reason"] = f"ambiguous or unknown drafter version tags {sorted(ids)}"
        return res
    if target_id not in ids:
        res["reason"] = (f"REJECT_VERSION_MISMATCH: drafter {ids.pop()} cannot be used as a "
                         f"{target_id} benchmark; 1017 receipts are historical context only")
        return res
    res.update(ok=True, reason="drafter version matches target")
    return res


def historical_1017_context() -> dict:
    return {
        "historical_1017_feasibility_context": list(HISTORICAL_1017),
        "usable_as_1214_performance": False,
        "note": "Nov 30 1017 feasibility only; never 1214 performance or quality evidence.",
    }


# ------------------------------------------------------------- accounting
def steady_overlap_tps(overlap_tokens: float, overlap_s: float) -> float:
    return overlap_tokens / overlap_s


def whole_run_wall_aggregate_tps(total_tokens: float, wall_s: float) -> float:
    return total_tokens / wall_s


def sum_slot_tps(per_slot_tps: list[float]) -> float:
    return float(sum(per_slot_tps))


def detect_rate_mismatch(aggregate_tps: float, np_slots: int, claimed_per_user_tps: float,
                         tol: float = 0.02) -> dict:
    implied = aggregate_tps / np_slots
    rel = abs(implied - claimed_per_user_tps) / claimed_per_user_tps
    return {"implied_per_user": round(implied, 2), "claimed_per_user": claimed_per_user_tps,
            "rel_diff": round(rel, 4), "mismatch": rel > tol}


def detect_convention_gap(steady: float, whole: float, ratio_limit: float = 1.25) -> dict:
    ratio = steady / whole
    return {"steady_over_whole": round(ratio, 3), "mismatch": ratio > ratio_limit,
            "rule": "never present steady-overlap and whole-run-wall as one throughput"}


def np_table(nps=NP_SWEEP) -> list[dict]:
    return [{
        "np": n, "per_slot_ctx": PER_SLOT_CTX, "total_c": n * PER_SLOT_CTX,
        "kv_k": "q8_0", "kv_v": "q8_0", "kv_bytes": None,
        "ttft_s": None, "p95_tpot_ms": None,
        "steady_overlap_tps": None, "whole_run_wall_aggregate_tps": None, "sum_slot_tps": None,
    } for n in nps]


# ------------------------------------------------------------ thermal guard
def evaluate_dimm_thermal_guard(sensors_c: dict | None, mode: str,
                                external_thermal_log: bool = False) -> dict:
    vals = {k: sensors_c[k] for k in DIMMS if sensors_c and sensors_c.get(k) is not None}
    res = {"mode": mode, "stop_c": DIMM_STOP_C, "host_alarm_c": HOST_ALARM_C,
           "readings_c": vals, "status": "", "ok": False}
    hot = {k: v for k, v in vals.items() if v >= DIMM_STOP_C}
    if hot:
        res["status"] = "ABORT_THERMAL_STOP"
        res["hot"] = hot
        return res
    missing = [k for k in DIMMS if k not in vals]
    if missing:
        if mode == "96T" and not external_thermal_log:
            res["status"] = "BLOCKED_NO_DIMM_SENSORS"
        elif mode == "96T":
            res["status"] = "PASS_EXTERNAL_LOG_REQUIRED"
            res["ok"] = True
        else:
            res["status"] = "WARN_PARTIAL_SENSORS"
            res["ok"] = mode == "48T"
        res["missing"] = missing
        return res
    res.update(status="PASS", ok=True)
    return res


# ----------------------------------------------------------------- MaxCrush
def gib_to_gb(gib: float) -> float:
    return gib * 2**30 / 1e9


def maxcrush_capacity() -> dict:
    backbone, full, mla_mib, engram = 91.47, 94.02, 895.38, 24.32
    return {
        "backbone_gib": backbone, "w_43L_mtp_1m_mla_gib": full, "packed_mla_1m_mib": mla_mib,
        "host_engram_ram_gib": engram, "single_mi210_gib": 64.0,
        "full_in_gb_decimal": round(gib_to_gb(full), 2),
        "nominal_96gb_in_gib": round(96e9 / 2**30, 2),
        "nominal_96gb_vs_94_02gib_unit_note": "96 GB decimal = 89.41 GiB < 94.02 GiB; do not conflate GB/GiB",
        "exceeds_single_mi210_64gib": full > 64.0,
        "dual_mi210_no_xgmi_pcie_accounting_required": True,
        "host_dependence": "optional Engram tables stay in host RAM; not zero host dependence",
    }


def maxcrush_checklist() -> list[dict]:
    items = [
        "Obtain codec/decoder access (closed invram-run, NVIDIA-specific kernels): not available locally",
        "Paired KLD vs AD-MXFP4 1214 on identical prompts/tokenizer/template (none in supplied evidence)",
        "Confirm LoRA parity (comparator runs uncensored LoRA; card does not)",
        "GiB/GB device-capacity accounting incl. 1M packed MLA and host Engram RAM",
        "Dual MI210 split: PCIe traffic accounting, no XGMI",
        "Matched 1214 baseline from this prep (not the 1017 artifact)",
    ]
    return [{"item": i, "status": "OPEN"} for i in items]


# ---------------------------------------------------------------- EXO quarantine
def exo_claims() -> list[dict]:
    raw = [
        ("single_stream_tps", "~201"), ("c8_aggregate_tps", "854 (claimed 123.1/user; 854/8=106.75)"),
        ("c16_aggregate_tps", "1127 (claimed 80.4/user; 1127/16=70.44)"),
        ("c32_aggregate_tps", "~1802"), ("ttft_25k_s", "5.01"),
    ]
    return [{"intake": "intake-4230", "claim": k, "value": v, "status": QUARANTINE_STATUS,
             "claim_anchors": [], "promotable_to_baseline": False} for k, v in raw]


def validate_exo_quarantine(claims: list[dict]) -> dict:
    bad = [c.get("claim") for c in claims
           if c.get("status") != QUARANTINE_STATUS or c.get("claim_anchors") != []
           or c.get("promotable_to_baseline") is not False]
    return {"ok": not bad and bool(claims), "violations": bad, "n": len(claims)}


def promote_to_baseline(claim: dict) -> None:
    if claim.get("status") == QUARANTINE_STATUS:
        raise PermissionError("QUARANTINED_STAGE1_UNVERIFIED claims cannot become baselines")


# ------------------------------------------------------------------- build
def inspect_files() -> dict:
    out = {}
    for k, p in (("model", MODEL), ("lora", LORA), ("template", TEMPLATE), ("binary", BINARY),
                 ("dspark_1017", DSPARK_1017)):
        pp = Path(p)
        out[k] = {"path": p, "exists": pp.exists(), "size_bytes": pp.stat().st_size if pp.exists() else None}
    shards = sorted(Path(MODEL).parent.glob("*-of-00010.gguf")) if Path(MODEL).parent.exists() else []
    out["model_shards_found"] = len(shards)
    return out


def build_packet() -> dict:
    ex = exo_claims()
    return {
        "task": TASK_ID, "offline": True, "live_server_contacted": False,
        "files": inspect_files(),
        "arms_48T_vs_96T": [arm_manifest("48T"), arm_manifest("96T")],
        "plain_vs_dspark": {
            "plain": build_command("48T"),
            "dspark_1017_on_1214": validate_dspark_drafter("1214", DSPARK_1017),
            "dspark_1214_placeholder": validate_dspark_drafter("1214", DSPARK_1214_PLACEHOLDER),
            "note": "no compatible 1214 DSpark drafter bound yet; arm blocked until one exists",
            **historical_1017_context(),
        },
        "np_table": np_table(),
        "accounting_examples": {
            "nov30_np16": {"steady_overlap_tps": 84.30, "whole_run_wall_aggregate_tps": 26.14,
                           "sum_slot_tps": 52.04, "gap": detect_convention_gap(84.30, 26.14)},
            "exo_c8": detect_rate_mismatch(854, 8, 123.1),
            "exo_c16": detect_rate_mismatch(1127, 16, 80.4),
        },
        "thermal_guard_96T_no_sensors": evaluate_dimm_thermal_guard(None, "96T"),
        "maxcrush": {"capacity": maxcrush_capacity(), "checklist": maxcrush_checklist()},
        "exo_4230": {"claims": ex, "quarantine": validate_exo_quarantine(ex)},
    }


def render_md(p: dict) -> str:
    c = p["maxcrush"]["capacity"]
    L = ["# MaxCrush (intake-4199) vs DS41F-1214 evidence packet", "",
         f"Task `{TASK_ID}`. Offline; no server contacted.", "", "## Capacity", "",
         f"- Backbone: {c['backbone_gib']} GiB; with 43L+MTP+1M packed MLA ({c['packed_mla_1m_mib']} MiB): {c['w_43L_mtp_1m_mla_gib']} GiB ({c['full_in_gb_decimal']} GB)",
         f"- Host Engram RAM: {c['host_engram_ram_gib']} GiB",
         f"- exceeds_single_mi210_64gib = {c['exceeds_single_mi210_64gib']}",
         f"- dual_mi210_no_xgmi_pcie_accounting_required = {c['dual_mi210_no_xgmi_pcie_accounting_required']}",
         f"- {c['nominal_96gb_vs_94_02gib_unit_note']}", "", "## Evidence checklist", ""]
    L += [f"- [ ] {i['item']}" for i in p["maxcrush"]["checklist"]]
    L += ["", "## Comparator", "", "Current :8074 is 1214 AD-MXFP4 + LoRA; 1017 Nov 30 receipts are "
          "`historical_1017_feasibility_context` only.", "", "## EXO intake-4230 (quarantined)", ""]
    L += [f"- {x['claim']}: {x['value']} — `{x['status']}`" for x in p["exo_4230"]["claims"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-maxcrush-md", required=True)
    a = ap.parse_args(argv)
    p = build_packet()
    Path(a.out_json).write_text(json.dumps(p, indent=2) + "\n")
    Path(a.out_maxcrush_md).write_text(render_md(p))
    return 0 if p["exo_4230"]["quarantine"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
