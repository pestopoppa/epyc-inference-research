#!/usr/bin/env python3
"""AK-ROOFLINE-TRIPWIRE-1: offline replay of pre-keep roofline tripwire over recorded keeps.

Zero live LLM/GPU/CPU inference. Replays the pre-keep roofline-plausibility tripwire
(`roofline_tripwire` wired through `loop/gates.py` and `loop/keep_screen.py`) against:
  1. All 88 recorded keeps in closed AutoKernel `experiments.db` stores (GPU + CPU),
  2. All verified Nov 2026 campaign `KEEP` receipts in `/mnt/raid0/llm/tmp/ak-*`
     (MI210 GPU + EPYC CPU quarter-24t, op-level and serving e2e, plus non-BW controls),
  3. Cross-check over all 244 `mi210_bandwidth_census.json` measured records, and
  4. Segregated synthetic above-ceiling canary fixtures proving `SUSPECT` (hold, never
     reject) triggers on GPU MI210 (>1638 GB/s), CPU quarter (>129 GB/s), CPU half-48t
     (>259.8 GB/s), and CPU full-host (>520 GB/s), while MI210 1550 GB/s remains
     `PLAUSIBLE` under the updated 1638 GB/s ceiling.

Emits `/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/AK-ROOFLINE-TRIPWIRE-1.json`
with zero raw integer literals >= 10^11 and zero ephemeral `/tmp/` paths.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics
from typing import Any

from .. import roofline_tripwire as rt
from ..loop import gates, keep_screen as ks
from . import ak_lesson_demote_replay as ldr

SCHEMA = "epyc.autokernel.roofline_tripwire_replay.v1"
TASK_ID = "AK-ROOFLINE-TRIPWIRE-1"
DEFAULT_OUTPUT = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "AK-ROOFLINE-TRIPWIRE-1.json"
)
CAMPAIGN_TMP_ROOT = Path("/mnt/raid0/llm/tmp")

# Exact active weight traffic constants grounded in census / GGUF headers:
# - 27B Q8_0 decode active weights: 27.02 GB (census: 27b-q8_0|dense_verify_aggregate_v5i|27.02GB|n8)
ACTIVE_BYTES_27B_Q8 = 27.02e9
# - Q38FN UD-IQ4_XS decode active weights: 5.70 GB (census: q38fn-ud-iq4xs-cpu|forward_m1_dense)
ACTIVE_BYTES_Q38FN_IQ4XS = 5.70e9
# - DS41 Q4 (~3.5B active Q4 weights) upper-bound active bytes per step: 2.50 GB
ACTIVE_BYTES_DS41_Q4_UB = 2.50e9
# - A3B Q8_0 F32 router weight [2048, 256]: 2,097,152 B
A3B_ROUTER_F32_BYTES = 2_097_152


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _assert_json_clean(payload: Any) -> None:
    """Enforce zero raw integer literals >= 10^11 and zero ephemeral /tmp/ paths."""
    raw = json.dumps(payload, sort_keys=True)
    if '"/tmp/' in raw or " /tmp/" in raw:
        raise ValueError("ephemeral /tmp/ path detected in durable JSON payload")

    def walk(obj: Any, trail: str) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, int):
            if abs(obj) >= 10**11:
                raise ValueError(f"integer literal >= 10^11 at {trail}: {obj}")
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{trail}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{trail}[{idx}]")

    walk(payload, "$")


def _median(vals: Any) -> float | None:
    if not isinstance(vals, list) or not vals:
        return None
    nums = [float(x) for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return statistics.median(nums) if nums else None


def _replay_experiments_dbs(
    ceilings: rt.CensusCeilings,
    ak_root: Path = ldr.DEFAULT_AUTOKERNEL_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay all kept / keep_candidate rows across closed AutoKernel `experiments.db` stores."""
    rows_out: list[dict[str, Any]] = []
    inputs_out: list[dict[str, Any]] = []

    for db_path, _inbox in ldr.discover_store_specs(ak_root):
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        conn.row_factory = sqlite3.Row
        db_rows = conn.execute(
            "SELECT * FROM experiments WHERE status IN ('kept', 'keep_candidate') ORDER BY rowid"
        ).fetchall()
        conn.close()
        if not db_rows:
            continue

        rel_store = str(db_path.relative_to(ak_root))
        inputs_out.append(
            {
                "kind": "experiments_db",
                "path": str(db_path),
                "sha256": _sha256_file(db_path),
                "keeps_count": len(db_rows),
            }
        )

        is_gpu_store = "loop-memory" in rel_store
        is_ds41_store = "ak-ds41-cpu" in rel_store
        is_q38fn_store = "ak-q38fn-cpu" in rel_store

        for idx, rec in enumerate(db_rows):
            payload = json.loads(rec["payload"])
            comp = payload.get("comparison") or {}
            surface = str(comp.get("surface") or "")
            recipe = str(comp.get("recipe") or "")
            eff = rec["effect_fraction"]
            speedup = (1.0 + float(eff)) if isinstance(eff, (int, float)) else None
            aid = str(rec["attempt_id"])[:10]
            sym = str(rec["target_symbol"] or rec["mechanism_id"] or "")[:48]

            if is_gpu_store:
                cand_tok_s = _median(comp.get("candidate_samples"))
                res = comp.get("residency") or {}
                vram_b = res.get("peak_vram_bytes")
                tok_per_step = 4.0 if "dec-b4" in surface else 1.0
                if isinstance(vram_b, (int, float)) and vram_b >= 20e9:
                    active_b = ACTIVE_BYTES_27B_Q8
                    basis = "27b-q8_0 census active weights (27.02 GB/step)"
                elif isinstance(vram_b, (int, float)) and vram_b > 0:
                    active_b = float(vram_b)
                    basis = (
                        f"DeepSeek-R1-1.5B-Q4_K_M peak_vram_bytes UB ({vram_b / 1e9:.2f} GB/step)"
                    )
                else:
                    active_b = None
                    basis = "missing vram/weight bytes"

                check = gates.roofline_plausibility(
                    lane="mi210",
                    active_bytes_per_step=active_b,
                    candidate_tok_s=cand_tok_s,
                    tokens_per_step=tok_per_step,
                    speedup_ratio=speedup,
                    ceilings=ceilings,
                )
                model_label = "Qwen3.8-27B-Q8_0" if (vram_b or 0) >= 20e9 else "DeepSeek-R1-1.5B-Q4_K_M"
                lane_note = f"mi210 ({surface})"
            else:
                cand_tok_s = comp.get("candidate_tok_s") or _median(comp.get("candidate_samples"))
                # cpu=0-95 with OMP_PROC_BIND=spread spans all 4 NUMA nodes (full-host DDR5 bus).
                lane = "cpu-full-host"
                if is_q38fn_store:
                    active_b = ACTIVE_BYTES_Q38FN_IQ4XS
                    model_label = "Qwen3.8-Flash-Next-UD-IQ4_XS"
                    basis = (
                        "census q38fn forward_m1_dense (5.70 GB/step) x tok/s conservative "
                        "UB (tokens_per_step=1.0; actual MTP d4 ~3.5x lower)"
                    )
                elif is_ds41_store:
                    active_b = ACTIVE_BYTES_DS41_Q4_UB
                    model_label = "DeepSeek-V4.1-Flash-Q4"
                    basis = (
                        "DS41-Q4 active weight UB (2.50 GB/step) x tok/s conservative "
                        "UB (tokens_per_step=1.0; actual DSpark b2 ~2x lower)"
                    )
                else:
                    active_b = None
                    model_label = recipe or "unknown-cpu"
                    basis = "unknown cpu model bytes"

                check = gates.roofline_plausibility(
                    lane=lane,
                    active_bytes_per_step=active_b,
                    candidate_tok_s=cand_tok_s,
                    tokens_per_step=1.0,
                    speedup_ratio=speedup,
                    ceilings=ceilings,
                )
                lane_note = f"cpu-full-host ({recipe or surface})"

            rows_out.append(
                {
                    "keep_id": f"db:{rel_store.replace('/experiments.db', '')}#{idx:02d}:{aid}",
                    "source_group": "experiments_db",
                    "source_store": rel_store,
                    "recorded_at": rec["recorded_at"],
                    "db_status": rec["status"],
                    "model": model_label,
                    "target": sym,
                    "lane_context": lane_note,
                    "lane": check.lane,
                    "ceiling_gbps": check.ceiling_gbps,
                    "speedup_ratio": round(speedup, 6) if speedup is not None else None,
                    "achieved_gbps": (
                        round(check.achieved_gbps, 3) if check.achieved_gbps is not None else None
                    ),
                    "utilization_pct": (
                        round(check.utilization_ratio * 100.0, 2)
                        if check.utilization_ratio is not None
                        else None
                    ),
                    "tripwire_status": check.status,
                    "hold": check.hold,
                    "rejected": check.rejected,
                    "derivation": check.derivation,
                    "bytes_basis": basis,
                }
            )

    return rows_out, inputs_out


def _load_campaign_json(row_name: str, inputs_out: list[dict[str, Any]]) -> dict[str, Any] | None:
    for sub in ("out/RESULT.json", "RESULT.json"):
        p = CAMPAIGN_TMP_ROOT / row_name / sub
        if p.is_file():
            inputs_out.append(
                {
                    "kind": "campaign_result_json",
                    "row": row_name,
                    "path": str(p),
                    "sha256": _sha256_file(p),
                }
            )
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def _max_nested_gbps(opperf: dict[str, Any]) -> tuple[float | None, str]:
    best_val: float | None = None
    best_lbl = ""
    for shape, sdata in (opperf.get("per_shape") or {}).items():
        for n_str, val in (sdata.get("GBps_by_n") or {}).items():
            if isinstance(val, (int, float)) and (best_val is None or float(val) > best_val):
                best_val = float(val)
                best_lbl = f"{shape} n={n_str}"
    return best_val, best_lbl


def _replay_campaign_keeps(
    ceilings: rt.CensusCeilings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay verified Nov 2026 GPU + CPU campaign KEEP receipts in `/mnt/raid0/llm/tmp/ak-*`."""
    rows_out: list[dict[str, Any]] = []
    inputs_out: list[dict[str, Any]] = []

    def add_row(
        keep_id: str,
        verdict_in: str,
        model: str,
        target: str,
        check: rt.RooflineCheck,
        basis: str,
        screen_status: str | None = None,
    ) -> None:
        rows_out.append(
            {
                "keep_id": keep_id,
                "source_group": "campaign_keep_receipt",
                "recorded_verdict": verdict_in,
                "model": model,
                "target": target,
                "lane": check.lane,
                "ceiling_gbps": check.ceiling_gbps,
                "baseline_gbps": (
                    round(check.baseline_gbps, 3) if check.baseline_gbps is not None else None
                ),
                "speedup_ratio": (
                    round(check.speedup_ratio, 6) if check.speedup_ratio is not None else None
                ),
                "achieved_gbps": (
                    round(check.achieved_gbps, 3) if check.achieved_gbps is not None else None
                ),
                "utilization_pct": (
                    round(check.utilization_ratio * 100.0, 2)
                    if check.utilization_ratio is not None
                    else None
                ),
                "tripwire_status": check.status,
                "keep_screen_status": screen_status,
                "hold": check.hold,
                "rejected": check.rejected,
                "derivation": check.derivation,
                "bytes_basis": basis,
            }
        )

    # 1. GPU MI210: ak-dtree0-q8inplace-gate-gpu-20261120 (direct measured GB/s, peak V3I)
    d = _load_campaign_json("ak-dtree0-q8inplace-gate-gpu-20261120", inputs_out)
    if d:
        peak_gbps, lbl = _max_nested_gbps(d["opgate"]["opperf-V3I"])
        chk = gates.roofline_plausibility(lane="mi210", achieved_gbps=peak_gbps, ceilings=ceilings)
        add_row(
            "ak-dtree0-q8inplace-gate-gpu-20261120",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            f"q8mf V3I inplace ({lbl})",
            chk,
            "direct measured opperf-V3I peak GB/s across all 27B shapes/widths",
        )

    # 2. GPU MI210: ak-dtree0-q8v5-gate-gpu-20261120 (direct measured GB/s, peak V5I-slc)
    d = _load_campaign_json("ak-dtree0-q8v5-gate-gpu-20261120", inputs_out)
    if d:
        peak_gbps, lbl = _max_nested_gbps(d["opgate"]["opperf-V5I-slc"])
        chk = gates.roofline_plausibility(lane="mi210", achieved_gbps=peak_gbps, ceilings=ceilings)
        add_row(
            "ak-dtree0-q8v5-gate-gpu-20261120",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            f"q8mf V5I-slc ({lbl})",
            chk,
            "direct measured opperf-V5I-slc peak GB/s across all 27B shapes/widths",
        )

    # 3. GPU MI210: ak-c22-q8wp-op-gpu-20261125 (Q8 W8 GEMV op gate -> ak-c22-q8wp-e2e KEEP)
    d = _load_campaign_json("ak-c22-q8wp-op-gpu-20261125", inputs_out)
    if d:
        best_shape = max(
            (
                (k, v["OFF"]["gbps"], v["PW2"]["gbps"], v["PW2"]["x_off"])
                for k, v in d["op_gbps_median"].items()
                if "PW2" in v and "x_off" in v["PW2"]
            ),
            key=lambda x: x[2],
        )
        shape_k, off_gbps, pw2_gbps, x_off = best_shape
        chk = gates.roofline_plausibility(
            lane="mi210",
            baseline_gbps=off_gbps,
            speedup_ratio=x_off,
            ceilings=ceilings,
        )
        scr = ks.op_keep_status({"ratio": x_off, "decisive": True}, roofline=chk)["status"]
        add_row(
            "ak-c22-q8wp-op-gpu-20261125",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            f"q8wp PW2 peak ({shape_k})",
            chk,
            f"OFF {off_gbps:.2f} GB/s x {x_off:.4f} = {pw2_gbps:.2f} GB/s (peak shape)",
            screen_status=scr,
        )

    # 4. GPU MI210: ak-c22-q8wp-e2e-gpu-20261125 (serving e2e KEEP)
    d = _load_campaign_json("ak-c22-q8wp-e2e-gpu-20261125", inputs_out)
    if d:
        spd = float(d["e2e_tok_s_ratio"])
        chk = gates.roofline_plausibility(
            op_name="verify dense Q8 GEMV/GEMM (q8mf6, V5I)",
            op_path="27b-df2-mi210",
            speedup_ratio=spd,
            ceilings=ceilings,
        )
        add_row(
            "ak-c22-q8wp-e2e-gpu-20261125",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            "q8wp served e2e (27B DF2)",
            chk,
            "census verify dense Q8 baseline (1071 GB/s) x e2e_tok_s_ratio",
        )

    # 5. GPU MI210: ak-c22-i8pc-gate-gpu-20261124-r6 (I8 per-channel GEMV KEEP)
    d = _load_campaign_json("ak-c22-i8pc-gate-gpu-20261124-r6", inputs_out)
    if d:
        peak_n, peak_r = max(d["op_ratio_by_n"].items(), key=lambda kv: float(kv[1]))
        chk = gates.roofline_plausibility(
            op_name="verify dense Q8 GEMV/GEMM (q8mf6, V5I)",
            op_path="27b-df2-mi210",
            speedup_ratio=float(peak_r),
            ceilings=ceilings,
        )
        add_row(
            "ak-c22-i8pc-gate-gpu-20261124-r6",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            f"i8pc GEMV peak (n={peak_n})",
            chk,
            f"census verify dense Q8 (1071 GB/s) x max op_ratio_by_n (n={peak_n})",
        )

    # 6. GPU MI210: ak-v5i-27b-dflash2-e2e-gpu-20261121 & np2 r2
    for row_name in ("ak-v5i-27b-dflash2-e2e-gpu-20261121", "ak-v5i-27b-dflash2-np2-gpu-20261121-r2"):
        d = _load_campaign_json(row_name, inputs_out)
        if d:
            ratio = float(d["summary"]["V"]["mean_ratio"])
            chk = gates.roofline_plausibility(
                op_name="verify dense Q8 GEMV/GEMM (q8mf6, V5I)",
                op_path="27b-df2-mi210",
                speedup_ratio=ratio,
                ceilings=ceilings,
            )
            add_row(
                row_name,
                str(d.get("verdict")),
                "Qwen3.8-27B-Q8_0",
                "V5I 27B DFlash2 served e2e",
                chk,
                "census verify dense Q8 (1071 GB/s) x V mean_ratio upper bound",
            )

    # 7. GPU MI210: ak-gdn-fused-gpu-20261123-r3 & served r4
    d = _load_campaign_json("ak-gdn-fused-gpu-20261123-r3", inputs_out)
    if d:
        peak_cell, peak_spd = max(
            ((k, float(v["speedup_on"])) for k, v in d["summary"]["d8"].items()),
            key=lambda kv: kv[1],
        )
        chk = gates.roofline_plausibility(
            op_name="GDN recurrence (fused tree GDN)",
            op_path="27b-df2-mi210",
            speedup_ratio=peak_spd,
            ceilings=ceilings,
        )
        add_row(
            "ak-gdn-fused-gpu-20261123-r3",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            f"gdn_fused_cuda peak ({peak_cell})",
            chk,
            "census GDN recurrence baseline (200 GB/s) x peak op speedup_on",
        )

    d = _load_campaign_json("ak-gdn-fused-served-27b-gpu-20261123-r4", inputs_out)
    if d:
        gdn_off = float(d["gdn_trace"]["OFF"]["gdn_ms_per_fwd"])
        gdn_on = float(d["gdn_trace"]["ON"]["gdn_ms_per_fwd"])
        spd = gdn_off / gdn_on
        chk = gates.roofline_plausibility(
            op_name="GDN recurrence (fused tree GDN)",
            op_path="27b-df2-mi210",
            speedup_ratio=spd,
            ceilings=ceilings,
        )
        add_row(
            "ak-gdn-fused-served-27b-gpu-20261123-r4",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            "gdn_fused served 27B np2",
            chk,
            f"census GDN (200 GB/s) x trace ratio ({gdn_off:.4f}/{gdn_on:.4f} ms/fwd)",
        )

    # 8. GPU MI210: ak-a3b-mmvf-chunk-np4-gpu-20261123 (paired with op timing)
    d = _load_campaign_json("ak-a3b-mmvf-chunk-np4-gpu-20261123", inputs_out)
    d_op = _load_campaign_json("ak-a3b-mmvf-chunk-gpu-20261123", inputs_out)
    if d and d_op:
        # Peak N>=9 bandwidth is N=9 (18.58 us for 2 MiB weight -> 112.9 GB/s)
        c8_n9_us = float(d_op["ratios"]["f32:9"]["us_c8_median"])
        off_n9_us = float(d_op["ratios"]["f32:9"]["us_off_median"])
        chk = gates.roofline_plausibility(
            lane="mi210",
            bytes_per_op=A3B_ROUTER_F32_BYTES,
            candidate_us=c8_n9_us,
            anchor_us=off_n9_us,
            ceilings=ceilings,
        )
        add_row(
            "ak-a3b-mmvf-chunk-np4-gpu-20261123",
            str(d.get("verdict")),
            "Qwen3.6-35B-A3B-MTP-Q8_0",
            "F32 router MMVF_CHUNK=8 (peak N=9)",
            chk,
            f"2,097,152 B / {c8_n9_us:.2f} us (vs {off_n9_us:.2f} us tiled MMF)",
        )

    # 9. GPU MI210: ak-mmid-split16-gpu-20261121-r3, r4, c18 (MUL_MAT_ID N=9..16)
    for row_name in (
        "ak-mmid-split16-gpu-20261121-r3",
        "ak-mmid-split16-gpu-20261121-r4",
        "ak-mmid-split16-c18-gpu-20261122",
    ):
        d = _load_campaign_json(row_name, inputs_out)
        if d:
            tps_ratio = float(d["e2e"]["implied_decode_tps_ratio"])
            chk = gates.roofline_plausibility(
                op_name="MUL_MAT_ID experts n=3",
                op_path="a3b-mtp-mi210",
                speedup_ratio=tps_ratio,
                ceilings=ceilings,
            )
            add_row(
                row_name,
                str(d.get("verdict")),
                "Qwen3.6-35B-A3B-MTP-Q8_0",
                "MUL_MAT_ID split16 served e2e",
                chk,
                "census MUL_MAT_ID experts baseline (780 GB/s) x implied_decode_tps_ratio",
            )

    # 10. GPU MI210: ak-c22-composite-gate-27b-gpu-20261126-r5 (composite served gate)
    d = _load_campaign_json("ak-c22-composite-gate-27b-gpu-20261126-r5", inputs_out)
    if d:
        c22_ms = float(d["per_arm"]["C22"]["mean_metric"])
        off_ms = float(d["per_arm"]["OFF"]["mean_metric"])
        chk = gates.roofline_plausibility(
            lane="mi210",
            bytes_per_op=ACTIVE_BYTES_27B_Q8,
            candidate_time_s=c22_ms / 1000.0,
            anchor_time_s=off_ms / 1000.0,
            ceilings=ceilings,
        )
        add_row(
            "ak-c22-composite-gate-27b-gpu-20261126-r5",
            str(d.get("verdict")),
            "Qwen3.8-27B-Q8_0",
            "C22 composite 27B verify round",
            chk,
            f"27.02 GB active weights / {c22_ms:.3f} ms per verify round",
        )

    # 11. GPU MI210 non-bandwidth / launch-bound tail keeps (must be NOT_APPLICABLE, 0 false holds)
    for row_name, label in (
        ("ak-27b-tail-fuse-gate-gpu-20261124-r2", "launch-bound tail fusion"),
        ("ak-c21-q8ip-nopack-gate-gpu-20261125-r3", "draft q8ip_permute nopack"),
        ("ak-c22-smallop-fuse-gate-gpu-20261125", "small-op tail fusion"),
    ):
        d = _load_campaign_json(row_name, inputs_out)
        if d:
            chk = gates.roofline_plausibility(lane="mi210", ceilings=ceilings)
            add_row(
                row_name,
                str(d.get("verdict")),
                "Qwen3.8-27B-Q8_0",
                label,
                chk,
                "launch-bound / non-bandwidth op (no op byte traffic -> NOT_APPLICABLE)",
            )

    # 12. CPU quarter-24t: ak-a3b-cpu-shexp-verify-gap-20261123-r6 (direct measured GB/s)
    d = _load_campaign_json("ak-a3b-cpu-shexp-verify-gap-20261123-r6", inputs_out)
    if d:
        rm4_cells = [
            (k, v) for k, v in (d.get("table") or {}).items() if "rm4" in k and "gbs_mean" in v
        ]
        peak_k, peak_v = max(rm4_cells, key=lambda kv: float(kv[1]["gbs_mean"]))
        chk = gates.roofline_plausibility(
            lane="cpu-quarter-24t",
            achieved_gbps=float(peak_v["gbs_mean"]),
            ceilings=ceilings,
        )
        add_row(
            "ak-a3b-cpu-shexp-verify-gap-20261123-r6",
            str(d.get("verdict")),
            "Qwen3.6-35B-A3B-MTP-Q8_0",
            f"shared_expert GGML_Q0_RM4 peak ({peak_k})",
            chk,
            f"direct measured gbs_mean on quarter q0 24T ({peak_k})",
        )

    # 13. CPU quarter-24t: ak-q38fn-cpu-gdnproj-fuse-20261123-r3 (bytes / ms_per_step)
    d = _load_campaign_json("ak-q38fn-cpu-gdnproj-fuse-20261123-r3", inputs_out)
    if d:
        gdn_bytes = float(d["gdn_bytes_per_step"])
        p3_ms = float(d["summary"]["prof_detail"]["P3-on"]["gdn_ms_per_step"])
        p1_ms = float(d["summary"]["prof_detail"]["P1-off"]["gdn_ms_per_step"])
        chk = gates.roofline_plausibility(
            lane="cpu-quarter-24t",
            bytes_per_op=gdn_bytes,
            candidate_us=p3_ms * 1000.0,
            anchor_us=p1_ms * 1000.0,
            ceilings=ceilings,
        )
        add_row(
            "ak-q38fn-cpu-gdnproj-fuse-20261123-r3",
            str(d.get("verdict")),
            "Qwen3.8-Flash-Next-UD-IQ4_XS",
            "gdn_proj fused (P3-on peak)",
            chk,
            f"{gdn_bytes / 1e9:.4f} GB / {p3_ms:.4f} ms (quarter 24T)",
        )

    # 14. CPU quarter-24t: ak-q38fn-cpu-gemv2-gate-20261125-r5, nongemv, c22-composite
    for row_name, arm_key, label in (
        ("ak-q38fn-cpu-gemv2-gate-20261125-r5", "ALL", "Q38FN CPU GEMV2 ALL"),
        ("ak-q38fn-nongemv-gate-d1k-cpu-20261125-r8", "ALL", "Q38FN CPU non-GEMV ALL"),
        ("ak-c22-composite-gate-q38fn-cpu-20261126", "C22", "Q38FN CPU C22 composite"),
    ):
        d = _load_campaign_json(row_name, inputs_out)
        if d:
            spd = float(d["per_arm"][arm_key]["speedup"])
            chk = gates.roofline_plausibility(
                op_name="forward m1 dense (UD-IQ4_XS)",
                op_path="flash-next-cpu",
                speedup_ratio=spd,
                ceilings=ceilings,
            )
            add_row(
                row_name,
                str(d.get("verdict")),
                "Qwen3.8-Flash-Next-UD-IQ4_XS",
                label,
                chk,
                f"census Q38FN forward m1 dense (60.6 GB/s) x {arm_key} speedup {spd:.4f}",
            )

    # 15. CPU quarter-24t: hostdepth, skinny-balance, conv-state-fwd
    for row_name, label in (
        ("ak-q38fn-cpu-hostdepth-gate-20261125-r3", "Q38FN CPU host-depth"),
        ("ak-q38fn-cpu-skinny-balance-greedy-20261125", "Q38FN CPU skinny-balance"),
        ("ak-cpu-conv-state-fwd-20261124-r5", "Q38FN CPU conv-state-fwd"),
    ):
        d = _load_campaign_json(row_name, inputs_out)
        if d:
            ratio = float(d["summary"]["on_over_off"]["ln"]["ratio"])
            chk = gates.roofline_plausibility(
                op_name="forward m1 dense (UD-IQ4_XS)",
                op_path="flash-next-cpu",
                speedup_ratio=ratio,
                ceilings=ceilings,
            )
            add_row(
                row_name,
                str(d.get("verdict")),
                "Qwen3.8-Flash-Next-UD-IQ4_XS",
                label,
                chk,
                f"census Q38FN forward m1 dense (60.6 GB/s) x paired ratio {ratio:.4f}",
            )

    return rows_out, inputs_out


def _crosscheck_census_records(ceilings: rt.CensusCeilings) -> dict[str, Any]:
    """Verify all 244 measured records in `mi210_bandwidth_census.json` against ceilings."""
    data = json.loads(Path(ceilings.census_path).read_text(encoding="utf-8"))
    records = data.get("records") or {}
    total = 0
    evaluated = 0
    suspect = 0
    by_lane_max: dict[str, dict[str, Any]] = {}

    for rec_key, rec in records.items():
        total += 1
        gbps = rec.get("gbps")
        if not isinstance(gbps, (int, float)) or gbps <= 0:
            continue
        dev = str(rec.get("device") or "mi210").lower()
        cfg = str(rec.get("config") or rec.get("shape") or "").lower()
        if dev == "mi210":
            lane = "mi210"
        elif "quarter" in cfg:
            lane = "cpu-quarter-24t"
        elif "half" in cfg:
            lane = "cpu-half-48t"
        elif "q0q2" in cfg or "unknown-d1k" in cfg:
            lane = "cpu-q0q2-72t"
        else:
            lane = "cpu-full-host"

        chk = gates.roofline_plausibility(lane=lane, achieved_gbps=float(gbps), ceilings=ceilings)
        evaluated += 1
        if chk.status == rt.STATUS_SUSPECT:
            suspect += 1
        cur = by_lane_max.get(chk.lane or lane)
        if cur is None or float(gbps) > cur["max_gbps"]:
            by_lane_max[chk.lane or lane] = {
                "max_gbps": round(float(gbps), 2),
                "ceiling_gbps": chk.ceiling_gbps,
                "utilization_pct": round(chk.utilization_ratio * 100.0, 2)
                if chk.utilization_ratio is not None
                else None,
                "record_key": rec_key,
            }

    return {
        "total_census_records": total,
        "evaluated_records": evaluated,
        "suspect_records": suspect,
        "max_by_lane": by_lane_max,
    }


def _run_synthetic_canaries(ceilings: rt.CensusCeilings) -> list[dict[str, Any]]:
    """Segregated synthetic fixtures proving SUSPECT hold (never reject) above every ceiling."""
    cases = [
        (
            "synth-mi210-above-1638",
            {"lane": "mi210", "baseline_gbps": 1071.0, "speedup_ratio": 1.60},
            rt.STATUS_SUSPECT,
            "1071.0 GB/s x 1.60 = 1713.6 GB/s > 1638.0 MI210 ceiling -> SUSPECT hold",
        ),
        (
            "synth-mi210-between-1500-and-1638",
            {"lane": "mi210", "achieved_gbps": 1550.0},
            rt.STATUS_PLAUSIBLE,
            "1550.0 GB/s <= 1638.0 updated MI210 ceiling (proves 1638 supersedes legacy 1500)",
        ),
        (
            "synth-cpu-quarter-above-129",
            {"lane": "cpu-quarter-24t", "baseline_gbps": 102.5, "speedup_ratio": 1.35},
            rt.STATUS_SUSPECT,
            "102.5 GB/s x 1.35 = 138.375 GB/s > 129.0 CPU quarter ceiling -> SUSPECT hold",
        ),
        (
            "synth-cpu-half48t-above-259.8",
            {"lane": "cpu-half-48t", "achieved_gbps": 280.0},
            rt.STATUS_SUSPECT,
            "280.0 GB/s > 259.8 CPU half-48t ceiling -> SUSPECT hold",
        ),
        (
            "synth-cpu-fullhost-above-520",
            {"lane": "cpu-full-host", "achieved_gbps": 560.0},
            rt.STATUS_SUSPECT,
            "560.0 GB/s > 520.0 CPU full-host ceiling -> SUSPECT hold",
        ),
    ]
    out = []
    e2e_pos = {
        "design": "ABBA",
        "same_run": True,
        "effect_pct": 5.0,
        "floor_pct": 1.0,
        "decisive": True,
    }
    for cid, kwargs, expected, desc in cases:
        chk = gates.roofline_plausibility(ceilings=ceilings, **kwargs)
        verdict = gates.roofline_plausibility_verdict(ceilings=ceilings, **kwargs)
        ks_res = ks.op_keep_status({"ratio": 1.60, "decisive": True}, e2e_pos, roofline=verdict)
        out.append(
            {
                "case_id": cid,
                "description": desc,
                "expected_status": expected,
                "actual_status": chk.status,
                "passed_expectation": chk.status == expected,
                "lane": chk.lane,
                "ceiling_gbps": chk.ceiling_gbps,
                "achieved_gbps": round(chk.achieved_gbps, 3) if chk.achieved_gbps is not None else None,
                "utilization_pct": (
                    round(chk.utilization_ratio * 100.0, 2)
                    if chk.utilization_ratio is not None
                    else None
                ),
                "hold": chk.hold,
                "rejected": chk.rejected,
                "requires_recheck": list(chk.requires_recheck),
                "gates_verdict_reason": verdict.reason or None,
                "keep_screen_status": ks_res["status"],
            }
        )
    return out


def build_replay(
    *,
    census_path: Path | str | None = None,
    ak_root: Path = ldr.DEFAULT_AUTOKERNEL_ROOT,
) -> dict[str, Any]:
    ceilings = rt.load_census_ceilings(census_path)
    db_rows, db_inputs = _replay_experiments_dbs(ceilings, ak_root=ak_root)
    camp_rows, camp_inputs = _replay_campaign_keeps(ceilings)
    all_keeps = [*db_rows, *camp_rows]
    census_check = _crosscheck_census_records(ceilings)
    canaries = _run_synthetic_canaries(ceilings)

    all_inputs = [
        {"kind": "bandwidth_census", "path": ceilings.census_path, "sha256": ceilings.census_sha256},
        *db_inputs,
        *camp_inputs,
    ]
    comp_h = hashlib.sha256()
    for item in sorted(all_inputs, key=lambda x: x["path"]):
        comp_h.update(f"{item['path']}:{item['sha256']}\n".encode("utf-8"))
    composite_sha256 = comp_h.hexdigest()

    plausible_n = sum(1 for r in all_keeps if r["tripwire_status"] == rt.STATUS_PLAUSIBLE)
    suspect_n = sum(1 for r in all_keeps if r["tripwire_status"] == rt.STATUS_SUSPECT)
    na_n = sum(1 for r in all_keeps if r["tripwire_status"] == rt.STATUS_NOT_APPLICABLE)
    rejected_n = sum(1 for r in all_keeps if r["rejected"] is True)
    gpu_keeps = [r for r in all_keeps if r["lane"] == "mi210"]
    cpu_keeps = [r for r in all_keeps if r["lane"] != "mi210"]

    def _lane_peak(subset: list[dict[str, Any]]) -> dict[str, Any] | None:
        bw = [r for r in subset if isinstance(r.get("achieved_gbps"), (int, float))]
        if not bw:
            return None
        top = max(bw, key=lambda r: float(r["utilization_pct"] or 0.0))
        return {
            "keep_id": top["keep_id"],
            "lane": top["lane"],
            "achieved_gbps": top["achieved_gbps"],
            "ceiling_gbps": top["ceiling_gbps"],
            "utilization_pct": top["utilization_pct"],
        }

    cpu_q = [r for r in cpu_keeps if r["lane"] == "cpu-quarter-24t"]
    cpu_full = [r for r in cpu_keeps if r["lane"] == "cpu-full-host"]

    payload = {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "handoff_anchor": "handoffs/active/autokernel-loop.md:468-472",
        "replayed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_inference": True,
        "ceilings_and_era_metadata": ceilings.to_metadata_dict(),
        "composite_sha256": composite_sha256,
        "summary": {
            "total_recorded_keeps": len(all_keeps),
            "db_recorded_keeps": len(db_rows),
            "campaign_receipt_keeps": len(camp_rows),
            "gpu_recorded_keeps": len(gpu_keeps),
            "cpu_recorded_keeps": len(cpu_keeps),
            "evaluated_plausible": plausible_n,
            "not_applicable_non_bw": na_n,
            "verified_keeps_suspect_false_holds": suspect_n,
            "rejected_by_tripwire": rejected_n,
            "peak_utilization_by_lane": {
                "mi210": _lane_peak(gpu_keeps),
                "cpu-quarter-24t": _lane_peak(cpu_q),
                "cpu-full-host": _lane_peak(cpu_full),
            },
            "synthetic_canaries_passed": sum(1 for c in canaries if c["passed_expectation"]),
            "synthetic_canaries_total": len(canaries),
            "census_records_suspect": census_check["suspect_records"],
            "acceptance_met": (
                suspect_n == 0
                and rejected_n == 0
                and all(c["passed_expectation"] for c in canaries)
                and census_check["suspect_records"] == 0
            ),
        },
        "census_records_crosscheck": census_check,
        "synthetic_canary_checks": canaries,
        "recorded_keeps_replay_table": all_keeps,
        "replayed_inputs": all_inputs,
    }
    _assert_json_clean(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay AK-ROOFLINE-TRIPWIRE-1 over recorded keeps")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    payload = build_replay()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8")
    s = payload["summary"]
    print(
        f"Wrote {args.output} ({len(text)} bytes) "
        f"keeps={s['total_recorded_keeps']} (gpu={s['gpu_recorded_keeps']}, cpu={s['cpu_recorded_keeps']}) "
        f"plausible={s['evaluated_plausible']} na={s['not_applicable_non_bw']} "
        f"false_holds={s['verified_keeps_suspect_false_holds']} "
        f"canaries={s['synthetic_canaries_passed']}/{s['synthetic_canaries_total']} "
        f"acceptance_met={s['acceptance_met']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
