#!/usr/bin/env python3
"""Assemble the DEPTH-ENV-1 measured context-depth throughput envelope.

Reads retained benchmark receipts across E22 (`E22-cpu-membw-ddr5-5600-20261129`)
and explicitly labeled historical reference eras (`pre-reset-20261020`,
`pre-E22-gpu-reference`) without ever mixing eras or fabricating unmeasured
cells. Emits a durable JSON receipt containing a clean Markdown table ready for
the OpenCode launch-flag session (table ONLY — no flag changes).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

TARGET_DEPTHS = ("1k", "16k", "32k", "48k", "64k", "128k")
E22_ERA = "E22-cpu-membw-ddr5-5600-20261129"
PRE_RESET_ERA = "pre-reset-20261020"
PRE_E22_GPU_ERA = "pre-E22-gpu-reference"
UNMEASURED_E22 = "UNMEASURED_E22"
UNMEASURED_PRE_RESET = "UNMEASURED_PRE_RESET"

DEFAULT_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_PATH = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "DEPTH-ENV-1-ENVELOPE.json"
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _rel_path(path: Path, research_root: Path) -> str:
    try:
        rel = path.resolve().relative_to(research_root.resolve())
        return f"repos/epyc-inference-research/{rel.as_posix()}"
    except ValueError:
        return path.as_posix()


def _unmeasured_cell(
    *,
    era: str,
    status: str = UNMEASURED_E22,
    notes: str = "No retained measurement at this depth in this era/topology.",
) -> dict[str, Any]:
    return {
        "status": status,
        "pp_tps": None,
        "tg_tps": None,
        "prompt_n": None,
        "source_commit": None,
        "binary_id": None,
        "era": era,
        "source_receipt": None,
        "notes": notes,
    }


def _measured_cell(
    *,
    pp_tps: float | None,
    tg_tps: float | None,
    prompt_n: int | None,
    source_commit: str,
    binary_id: str,
    era: str,
    source_receipt: str,
    notes: str,
    status: str = "MEASURED",
) -> dict[str, Any]:
    return {
        "status": status,
        "pp_tps": round(pp_tps, 2) if pp_tps is not None else None,
        "tg_tps": round(tg_tps, 2) if tg_tps is not None else None,
        "prompt_n": prompt_n,
        "source_commit": source_commit,
        "binary_id": binary_id,
        "era": era,
        "source_receipt": source_receipt,
        "notes": notes,
    }


def _build_q38fn_cpu_48t_e22_rows(
    research_root: Path,
) -> list[dict[str, Any]]:
    data_dir = research_root / "data" / "c26-campaign-20261130"

    # 1) C27-r3 dc7f6eb49 primary policy row (fa_split_kv=1, GGML_IQK_FA=0)
    nonweight_path = data_dir / "POST1129-CPU-NONWEIGHT-LEVERS-NODES23.json"
    iqk_fa_path = data_dir / "POST1129-IQK-FA-Q38FN-NODES23.json"
    recal_path = data_dir / "c26_post1129_specdec_recal_q38fn_48t_nodes23.json"
    draft_fa_path = data_dir / "Q38FN-DRAFT-FA-WINDOW.json"

    nonweight = _load_json(nonweight_path)
    iqk_fa = _load_json(iqk_fa_path)
    recal = _load_json(recal_path)
    draft_fa = _load_json(draft_fa_path)

    dc7f_bin = "cpu-20261201-dc7f6eb49-c27r3"
    c27_bin = "c27-a57f61826"
    c26_bin = "cpu-20261130-ce91b69d2-c26"

    # C27-r3 (dc7f6eb49) primary row: d1k from nonweight_win10_on, d16k from C26 D4_p0.50
    # (noted as C26 predecessor commit), d32k/d64k from POST1129-IQK-FA-Q38FN-NODES23 fa_split_kv
    c27r3_cells = {
        "1k": _measured_cell(
            pp_tps=nonweight["summary"]["d1k"]["pp"]["on_mean"],
            tg_tps=nonweight["summary"]["d1k"]["tg"]["on_mean"],
            prompt_n=nonweight["blocks"][0]["nonweight_win10_on"]["d1k"]["prompt_n"],
            source_commit=nonweight["build_sha"],
            binary_id=dc7f_bin,
            era=nonweight["era"],
            source_receipt=_rel_path(nonweight_path, research_root),
            notes="arm=nonweight_win10_on, MTP, Nodes 2+3 48T; 4-block ABBA mean",
        ),
        "16k": _measured_cell(
            pp_tps=recal["summary"]["D4_p0.50"]["d16k"]["mean_pp"],
            tg_tps=recal["summary"]["D4_p0.50"]["d16k"]["mean_tg"],
            prompt_n=next(
                leg["prompt_n"]
                for leg in recal["legs"]
                if leg["config"] == "D4_p0.50" and leg["depth"] == "d16k"
            ),
            source_commit=recal["commit"],
            binary_id=c26_bin,
            era=E22_ERA,
            source_receipt=_rel_path(recal_path, research_root),
            notes="arm=D4_p0.50 (p=21979), C26 pre-C27r3 MTP recal on Nodes 2+3 48T",
        ),
        "32k": _measured_cell(
            pp_tps=iqk_fa["summary"]["d32k"]["pp"]["off_mean"],
            tg_tps=iqk_fa["summary"]["d32k"]["tg"]["off_mean"],
            prompt_n=iqk_fa["blocks"][0]["fa_split_kv"]["d32k"]["prompt_n"],
            source_commit=iqk_fa["build_sha"],
            binary_id=dc7f_bin,
            era=iqk_fa["era"],
            source_receipt=_rel_path(iqk_fa_path, research_root),
            notes="arm=fa_split_kv (GGML_IQK_FA=0 adopted policy), Nodes 2+3 48T",
        ),
        "48k": _unmeasured_cell(era=E22_ERA),
        "64k": _measured_cell(
            pp_tps=iqk_fa["summary"]["d64k"]["pp"]["off_mean"],
            tg_tps=iqk_fa["summary"]["d64k"]["tg"]["off_mean"],
            prompt_n=iqk_fa["blocks"][0]["fa_split_kv"]["d64k"]["prompt_n"],
            source_commit=iqk_fa["build_sha"],
            binary_id=dc7f_bin,
            era=iqk_fa["era"],
            source_receipt=_rel_path(iqk_fa_path, research_root),
            notes="arm=fa_split_kv (GGML_IQK_FA=0 adopted policy), p=58574, Nodes 2+3 48T",
        ),
        "128k": _unmeasured_cell(
            era=E22_ERA,
            notes="UNMEASURED under E22; see separate pre-reset-20261020 Q38FN depth row.",
        ),
    }

    # 2) C27 (a57f61826) FULL_C27 sparse-FA depth curve row (1k, 32k, 64k + d16k gate)
    vs_v10_path = data_dir / "c27_vs_v10_cpu_48t_gate_nodes23.json"
    vs_v10 = _load_json(vs_v10_path)
    c27_d16k_legs = [
        leg
        for leg in vs_v10["q38fn_serve_mtp_d4_p050"]["legs"]
        if leg["arm"] == "c27" and leg["depth"] == "d16k"
    ]
    c27_d16k_pp = mean(leg["pp_tps"] for leg in c27_d16k_legs)
    c27_d16k_tg = vs_v10["q38fn_serve_mtp_d4_p050"]["summary"]["d16k"]["c27_tg"]

    full_c27_summary = draft_fa["summary"]["BASE_FULL_C27"]
    full_c27_rows = draft_fa["rows"]
    p_1k = next(r["prompt_n"] for r in full_c27_rows if r["arm"] == "FULL_C27" and r["depth"] == "d1k")
    p_32k = next(r["prompt_n"] for r in full_c27_rows if r["arm"] == "FULL_C27" and r["depth"] == "d32k")
    p_64k = next(r["prompt_n"] for r in full_c27_rows if r["arm"] == "FULL_C27" and r["depth"] == "d64k")

    c27_cells = {
        "1k": _measured_cell(
            pp_tps=full_c27_summary["d1k"]["pp_tps"],
            tg_tps=full_c27_summary["d1k"]["tg_tps"],
            prompt_n=p_1k,
            source_commit=draft_fa["commit"],
            binary_id=c27_bin,
            era=E22_ERA,
            source_receipt=_rel_path(draft_fa_path, research_root),
            notes="arm=FULL_C27 (sparse FA top_k=2051), Nodes 2+3 48T",
        ),
        "16k": _measured_cell(
            pp_tps=c27_d16k_pp,
            tg_tps=c27_d16k_tg,
            prompt_n=c27_d16k_legs[0]["prompt_n"],
            source_commit=vs_v10["c27_commit"],
            binary_id=c27_bin,
            era=E22_ERA,
            source_receipt=_rel_path(vs_v10_path, research_root),
            notes="arm=c27 q38fn_serve_mtp_d4_p050, p=20177, Nodes 2+3 48T",
        ),
        "32k": _measured_cell(
            pp_tps=full_c27_summary["d32k"]["pp_tps"],
            tg_tps=full_c27_summary["d32k"]["tg_tps"],
            prompt_n=p_32k,
            source_commit=draft_fa["commit"],
            binary_id=c27_bin,
            era=E22_ERA,
            source_receipt=_rel_path(draft_fa_path, research_root),
            notes="arm=FULL_C27 (sparse FA top_k=2051), p=34976, Nodes 2+3 48T",
        ),
        "48k": _unmeasured_cell(era=E22_ERA),
        "64k": _measured_cell(
            pp_tps=full_c27_summary["d64k"]["pp_tps"],
            tg_tps=full_c27_summary["d64k"]["tg_tps"],
            prompt_n=p_64k,
            source_commit=draft_fa["commit"],
            binary_id=c27_bin,
            era=E22_ERA,
            source_receipt=_rel_path(draft_fa_path, research_root),
            notes="arm=FULL_C27 (sparse FA top_k=2051), p=69936, Nodes 2+3 48T",
        ),
        "128k": _unmeasured_cell(
            era=E22_ERA,
            notes="UNMEASURED under E22; see separate pre-reset-20261020 Q38FN depth row.",
        ),
    }

    return [
        {
            "row_id": "q38fn-cpu-48t-e22-c27r3",
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (125B)",
            "topology": "CPU 48T (Nodes 2+3, --cpunodebind=2,3 --membind=2,3)",
            "era": E22_ERA,
            "regime": "served_mtp_fa_split_kv",
            "cells": c27r3_cells,
        },
        {
            "row_id": "q38fn-cpu-48t-e22-full-c27",
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (125B)",
            "topology": "CPU 48T (Nodes 2+3, --interleave=2,3)",
            "era": E22_ERA,
            "regime": "served_mtp_full_c27_sparse_fa",
            "cells": c27_cells,
        },
    ]


def _build_q38fn_cpu_96t_e22_row(research_root: Path) -> dict[str, Any]:
    return {
        "row_id": "q38fn-cpu-96t-e22",
        "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (125B)",
        "topology": "CPU 96T (whole-host)",
        "era": E22_ERA,
        "regime": "served_mtp",
        "cells": {
            depth: _unmeasured_cell(
                era=E22_ERA,
                notes=(
                    "No committed E22 96T Q38FN served context-depth JSON retained in "
                    "epyc-inference-research/data/; see pre-reset-20261020 96T row for "
                    "historical shape only."
                ),
            )
            for depth in TARGET_DEPTHS
        },
    }


def _build_q38fn_pre_reset_rows(research_root: Path) -> list[dict[str, Any]]:
    summary_path = research_root / "data" / "q38fn-threads-depth-20261020" / "summary.json"
    summary = _load_json(summary_path)
    rel = _rel_path(summary_path, research_root)
    commit = "b0ba1d427"
    binary_id = "cpu-20261004-b0ba1d427"

    rows: list[dict[str, Any]] = []
    arm_specs = [
        ("A", "CPU 48T (-t48 -tb48, taskset 0-95 interleave=all)", "q38fn-cpu-48t-prereset"),
        ("B", "CPU 48T/96T (-t48 -tb96, taskset 0-95 interleave=all)", "q38fn-cpu-t48-tb96-prereset"),
        ("C", "CPU 96T (-t96 -tb96, taskset 0-95 interleave=all)", "q38fn-cpu-96t-prereset"),
    ]
    depth_map = {
        "1k": (512, "depth=512 (nearest shallow anchor to 1k; 4096-tok prefill tail)"),
        "32k": (32768, "depth=32768 via slot restore"),
        "64k": (65536, "depth=65536 via slot restore"),
        "128k": (131072, "depth=131072 via slot restore"),
    }
    for arm_key, topo, row_id in arm_specs:
        cells: dict[str, Any] = {}
        for d_label in TARGET_DEPTHS:
            if d_label in depth_map:
                ctx_val, note = depth_map[d_label]
                pp_list = summary["prefill"].get(f"{arm_key}@{ctx_val}", [])
                tg_list = summary["decode"].get(f"{arm_key}@{ctx_val}", [])
                cells[d_label] = _measured_cell(
                    pp_tps=mean(pp_list) if pp_list else None,
                    tg_tps=mean(tg_list) if tg_list else None,
                    prompt_n=ctx_val,
                    source_commit=commit,
                    binary_id=binary_id,
                    era=PRE_RESET_ERA,
                    source_receipt=rel,
                    notes=f"{note}; pre-2026-11-29 DDR5-5600 reset (quarantined vs E22)",
                )
            else:
                cells[d_label] = _unmeasured_cell(
                    era=PRE_RESET_ERA,
                    status=UNMEASURED_PRE_RESET,
                    notes="Not swept in q38fn-threads-depth-20261020 (swept 512/8k/32k/64k/128k).",
                )
        rows.append(
            {
                "row_id": row_id,
                "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (125B)",
                "topology": topo,
                "era": PRE_RESET_ERA,
                "regime": "served_mtp_f16_kv_prereset",
                "cells": cells,
            }
        )
    return rows


def _build_a3b_cpu_rows(research_root: Path) -> list[dict[str, Any]]:
    data_dir = research_root / "data" / "c26-campaign-20261130"
    numa_path = data_dir / "POST1129-NUMA-PLACEMENT-24T-NODE1.json"
    recal_d32k_path = data_dir / "POST1129-CPU-SPECDEC-RECAL-A3B-24T-D32K-NODE1.json"
    iqk_fa_a3b_path = data_dir / "POST1129-IQK-FA-A3B-AND-KLD-NODE1.json"
    splitkv_48t_path = data_dir / "c26_cpu_fa_splitkv_maxn_48t_nodes23.json"

    numa = _load_json(numa_path)
    recal_d32k = _load_json(recal_d32k_path)
    iqk_fa_a3b = _load_json(iqk_fa_a3b_path)
    splitkv_48t = _load_json(splitkv_48t_path)

    dc7f_bin = "cpu-20261201-dc7f6eb49-c27r3"
    c26_bin = "cpu-20261130-ce91b69d2-c26"

    # Compute iqk_fa_on mean at prompt_n=47279 (~46.2k / near-48k)
    iqk_on_d32k_runs = [blk["iqk_fa_on"]["d32k"] for blk in iqk_fa_a3b["a3b_abba"]]
    iqk_on_pp = mean(r["pp_tps"] for r in iqk_on_d32k_runs)
    iqk_on_tg = mean(r["tg_tps"] for r in iqk_on_d32k_runs)

    # Plain vs MTP at prompt_n=46551..48735 (near-48k actual context depth)
    plain_46k = recal_d32k["d32k_arms"]["a3b_q8_plain"]
    mtp_48k = recal_d32k["d32k_arms"]["a3b_q8_mtp_d2"]

    a3b_24t_cells = {
        "1k": _measured_cell(
            pp_tps=numa["summary"]["a3b"]["d1k"]["local_pp_tps"],
            tg_tps=numa["summary"]["a3b"]["d1k"]["local_tg_tps"],
            prompt_n=numa["models"]["a3b"][0]["local_node1"]["d1k"]["prompt_n"],
            source_commit=numa["build_sha"],
            binary_id=dc7f_bin,
            era=numa["era"],
            source_receipt=_rel_path(numa_path, research_root),
            notes="arm=local_node1 (MTP, adopted local NUMA), Node 1 24T",
        ),
        "16k": _measured_cell(
            pp_tps=numa["summary"]["a3b"]["d16k"]["local_pp_tps"],
            tg_tps=numa["summary"]["a3b"]["d16k"]["local_tg_tps"],
            prompt_n=numa["models"]["a3b"][0]["local_node1"]["d16k"]["prompt_n"],
            source_commit=numa["build_sha"],
            binary_id=dc7f_bin,
            era=numa["era"],
            source_receipt=_rel_path(numa_path, research_root),
            notes="arm=local_node1 (MTP), p=16380, Node 1 24T",
        ),
        "32k": _measured_cell(
            pp_tps=numa["summary"]["a3b"]["d32k"]["local_pp_tps"],
            tg_tps=numa["summary"]["a3b"]["d32k"]["local_tg_tps"],
            prompt_n=numa["models"]["a3b"][0]["local_node1"]["d32k"]["prompt_n"],
            source_commit=numa["build_sha"],
            binary_id=dc7f_bin,
            era=numa["era"],
            source_receipt=_rel_path(numa_path, research_root),
            notes="arm=local_node1 (MTP), p=32736, Node 1 24T",
        ),
        "48k": _measured_cell(
            pp_tps=plain_46k["pp_ci95"]["mean"],
            tg_tps=plain_46k["tg_ci95"]["mean"],
            prompt_n=plain_46k["runs"][0]["prompt_n"],
            source_commit=recal_d32k["build_sha"],
            binary_id=dc7f_bin,
            era=recal_d32k["era"],
            source_receipt=_rel_path(recal_d32k_path, research_root),
            status="MEASURED_APPROX_DEPTH",
            notes=(
                f"a3b_q8_plain at actual prompt_n={plain_46k['runs'][0]['prompt_n']} (~45.5k, "
                f"stored in d32k_arms; MTP_d2 at prompt_n={mtp_48k['runs'][0]['prompt_n']} "
                f"is {mtp_48k['pp_ci95']['mean']:.2f} pp / {mtp_48k['tg_ci95']['mean']:.2f} tg; "
                f"iqk_fa_on MTP at p=47279 is {iqk_on_pp:.2f} pp / {iqk_on_tg:.2f} tg)"
            ),
        ),
        "64k": _unmeasured_cell(era=E22_ERA),
        "128k": _unmeasured_cell(era=E22_ERA),
    }

    # A3B 48T row from c26_cpu_fa_splitkv_maxn_48t_nodes23.json
    skv1_legs = [leg for leg in splitkv_48t["a3b_np4_d32k"]["legs"] if leg["split_kv"] == 1]
    np1_4k_pp = mean(leg["np1"]["pp_tps"] for leg in skv1_legs)
    np1_4k_tg = mean(leg["np1"]["tg_tps"] for leg in skv1_legs)
    np1_4k_p = skv1_legs[0]["np1"]["prompt_n"]

    np4_summary = splitkv_48t["a3b_np4_d32k"]["summary"]
    np4_slots_pp = [
        slot["pp_tps"] for leg in skv1_legs for slot in leg["np4_slots"]
    ]

    np4_slot_tg = mean(leg["np4_mean_slot_tg_tps"] for leg in skv1_legs)
    a3b_48t_cells = {
        "1k": _measured_cell(
            pp_tps=np1_4k_pp,
            tg_tps=np1_4k_tg,
            prompt_n=np1_4k_p,
            source_commit=splitkv_48t["commit"],
            binary_id=c26_bin,
            era=E22_ERA,
            source_receipt=_rel_path(splitkv_48t_path, research_root),
            status="MEASURED_APPROX_DEPTH",
            notes="np=1 d4k anchor (p=4423, split_kv=1), Nodes 2+3 48T; 1k exact unmeasured",
        ),
        "16k": _unmeasured_cell(era=E22_ERA),
        "32k": _measured_cell(
            pp_tps=mean(np4_slots_pp),
            tg_tps=np4_summary["np4_agg_tg_skv1"],
            prompt_n=sum(s["prompt_n"] for s in skv1_legs[0]["np4_slots"]),
            source_commit=splitkv_48t["commit"],
            binary_id=c26_bin,
            era=E22_ERA,
            source_receipt=_rel_path(splitkv_48t_path, research_root),
            notes=(
                "np=4 aggregate across 4x8992=35968 KV tokens (split_kv=1, mean slot tg="
                f"{np4_slot_tg:.2f}); np=1 d32k unmeasured at 48T"
            ),
        ),
        "48k": _unmeasured_cell(era=E22_ERA),
        "64k": _unmeasured_cell(era=E22_ERA),
        "128k": _unmeasured_cell(era=E22_ERA),
    }

    return [
        {
            "row_id": "a3b-cpu-24t-e22",
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
            "topology": "CPU 24T (Node 1 local, cores 24-47)",
            "era": E22_ERA,
            "regime": "served_local_node1",
            "cells": a3b_24t_cells,
        },
        {
            "row_id": "a3b-cpu-48t-e22",
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
            "topology": "CPU 48T (Nodes 2+3)",
            "era": E22_ERA,
            "regime": "served_mtp_np1_and_np4",
            "cells": a3b_48t_cells,
        },
    ]


def _build_27b_mi210_rows(research_root: Path) -> list[dict[str, Any]]:
    data_dir = research_root / "data" / "c26-campaign-20261130"
    gdn_path = data_dir / "c26_gdn_arm1_sublayer_verdict.json"
    det_path = data_dir / "c26_step37a_det_27b_champion_smoke.json"
    vattn_path = data_dir / "VATTN-LIMITER-1-AND-Q8-MULTICOL-MI210.json"
    kv_evict_path = data_dir / "KV-EVICT-COST-2.json"

    gdn = _load_json(gdn_path)
    det = _load_json(det_path)
    vattn = _load_json(vattn_path)
    kv_evict = _load_json(kv_evict_path)

    sub1_d4k = [r for r in gdn["serve_legs"] if r["sublayer"] == 1 and r["depth"] == "d4k"]
    sub1_d16k = [r for r in gdn["serve_legs"] if r["sublayer"] == 1 and r["depth"] == "d16k"]

    det_arm = next(a for a in det["arms"] if a["arm"] == "det_on_p00")
    det_d4k_runs = det_arm["depths"]["d4k"]["runs"]
    det_d16k_runs = det_arm["depths"]["d16k"]["runs"]

    vattn_32k = next(
        row
        for row in vattn["depth_x_width_sweep"]
        if row["n_depth"] == 32768 and row["n_prompt"] == 1
    )

    ref_128k = next(
        row
        for row in kv_evict["device_breakeven_rows"]
        if row["row_id"] == "REF-GPU-27B-LONGCTX-128K-500K"
    )

    e22_cells = {
        "1k": _measured_cell(
            pp_tps=mean(r["pp_tps"] for r in sub1_d4k),
            tg_tps=mean(r["tg_tps"] for r in sub1_d4k),
            prompt_n=sub1_d4k[0]["prompt_n"],
            source_commit=gdn["commit"],
            binary_id=f"gpu-c26-sublayer-{gdn['commit']}",
            era=E22_ERA,
            source_receipt=_rel_path(gdn_path, research_root),
            status="MEASURED_APPROX_DEPTH",
            notes=(
                f"d4k anchor (p={sub1_d4k[0]['prompt_n']}, DFlash2 sublayer=1); "
                f"det_on_p00 at p=3453 is {mean(r['pp'] for r in det_d4k_runs):.2f} pp / "
                f"{mean(r['tg'] for r in det_d4k_runs):.2f} tg ({_rel_path(det_path, research_root)})"
            ),
        ),
        "16k": _measured_cell(
            pp_tps=mean(r["pp_tps"] for r in sub1_d16k),
            tg_tps=mean(r["tg_tps"] for r in sub1_d16k),
            prompt_n=sub1_d16k[0]["prompt_n"],
            source_commit=gdn["commit"],
            binary_id=f"gpu-c26-sublayer-{gdn['commit']}",
            era=E22_ERA,
            source_receipt=_rel_path(gdn_path, research_root),
            notes=(
                f"DFlash2 sublayer=1 at p={sub1_d16k[0]['prompt_n']}; "
                f"det_on_p00 at p=14658 is {mean(r['pp'] for r in det_d16k_runs):.2f} pp / "
                f"{mean(r['tg'] for r in det_d16k_runs):.2f} tg ({_rel_path(det_path, research_root)})"
            ),
        ),
        "32k": _measured_cell(
            pp_tps=None,
            tg_tps=vattn_32k["avg_ts"],
            prompt_n=vattn_32k["n_depth"],
            source_commit=vattn["build_sha"],
            binary_id=f"gpu-20261201-{vattn['build_sha']}-c27r3",
            era=E22_ERA,
            source_receipt=_rel_path(vattn_path, research_root),
            notes="plain llama-bench depth_x_width_sweep (n_prompt=1, no DFlash2); pp not swept",
        ),
        "48k": _unmeasured_cell(era=E22_ERA),
        "64k": _unmeasured_cell(era=E22_ERA),
        "128k": _unmeasured_cell(
            era=E22_ERA,
            notes="UNMEASURED in E22 C26/C27 receipts; see pre-E22-gpu-reference row (HBM2e unchanged).",
        ),
    }

    pre_e22_gpu_cells = {
        d: _unmeasured_cell(
            era=PRE_E22_GPU_ERA,
            status="UNMEASURED_PRE_RESET",
            notes="Reference row covers 128k->500k long-context regime only.",
        )
        for d in TARGET_DEPTHS
    }
    pre_e22_gpu_cells["128k"] = _measured_cell(
        pp_tps=ref_128k["measured_rates"]["pp_tps"],
        tg_tps=ref_128k["measured_rates"]["tg_short_tps"],
        prompt_n=ref_128k["measured_rates"]["ctx_short_tokens"],
        source_commit="pre-E22-gpu-ref",
        binary_id="pre-E22-mi210-hbm2e-ref",
        era=PRE_E22_GPU_ERA,
        source_receipt=_rel_path(kv_evict_path, research_root),
        notes=(
            "REF-GPU-27B-LONGCTX-128K-500K (HBM2e unchanged across 2026-11-29 DDR5 reset; "
            "cites long-context-program.md:248; tg_deep at 500k=7.0 t/s)"
        ),
    )

    return [
        {
            "row_id": "27b-q8-mi210-e22",
            "model": "Qwen3.8-27B-Q8_0",
            "topology": "MI210 GPU (ROCm0)",
            "era": E22_ERA,
            "regime": "served_dflash2_and_bench",
            "cells": e22_cells,
        },
        {
            "row_id": "27b-q8-mi210-pre-e22-ref",
            "model": "Qwen3.8-27B-Q8_0",
            "topology": "MI210 GPU (ROCm0, long-ctx ref)",
            "era": PRE_E22_GPU_ERA,
            "regime": "long_context_128k_ref",
            "cells": pre_e22_gpu_cells,
        },
    ]


def _build_q38fn_hybrid_rows(research_root: Path) -> list[dict[str, Any]]:
    data_dir = research_root / "data" / "c26-campaign-20261130"
    hybrid16_path = data_dir / "C24-MOE-CACHE-CPUSHARE-Q38FN-HYBRID-MI210.json"
    hybrid48_path = data_dir / "c26_step35g_lid_recheck_q38fn.json"

    hybrid16 = _load_json(hybrid16_path)
    hybrid48 = _load_json(hybrid48_path)

    best_arm = hybrid16["arms"]["q38fn_mtp_ncmoe10_cache6g_cs0p0"]
    hybrid16_cells = {
        "1k": _measured_cell(
            pp_tps=best_arm["median_pp_ts"],
            tg_tps=best_arm["median_tg_ts"],
            prompt_n=None,
            source_commit=hybrid16["commit"],
            binary_id=f"hybrid-20261201-{hybrid16['commit']}-c27r3",
            era=E22_ERA,
            source_receipt=_rel_path(hybrid16_path, research_root),
            notes=(
                "arm=q38fn_mtp_ncmoe10_cache6g_cs0p0 (-ncmoe 10 --moe-cache-mib 6144 "
                f"--moe-cache-cpu-share 0.0, peak_tg={best_arm['peak_tg_ts']}); "
                "3 short prompts (prompt_n not logged in receipt)"
            ),
        ),
        "16k": _unmeasured_cell(era=E22_ERA),
        "32k": _unmeasured_cell(era=E22_ERA),
        "48k": _unmeasured_cell(era=E22_ERA),
        "64k": _unmeasured_cell(era=E22_ERA),
        "128k": _unmeasured_cell(era=E22_ERA),
    }

    h48_arm = hybrid48["q38fn"][0]
    hybrid48_cells = {
        "1k": _measured_cell(
            pp_tps=h48_arm["depths"]["d1k"]["pp"],
            tg_tps=h48_arm["depths"]["d1k"]["tg"],
            prompt_n=h48_arm["depths"]["d1k"]["prompt_n"],
            source_commit="dd7a383ab",
            binary_id="cpu+gpu-20261130-858ab4376-c26+",
            era=E22_ERA,
            source_receipt=_rel_path(hybrid48_path, research_root),
            notes="MI210 + 48T (0-47), -ncmoe 6, DFlash2 (#35g); included as distinct 48T hybrid comparator",
        ),
        "16k": _measured_cell(
            pp_tps=h48_arm["depths"]["d24k"]["pp"],
            tg_tps=h48_arm["depths"]["d24k"]["tg"],
            prompt_n=h48_arm["depths"]["d24k"]["prompt_n"],
            source_commit="dd7a383ab",
            binary_id="cpu+gpu-20261130-858ab4376-c26+",
            era=E22_ERA,
            source_receipt=_rel_path(hybrid48_path, research_root),
            status="MEASURED_APPROX_DEPTH",
            notes="d24k (p=24948) on MI210 + 48T (0-47), -ncmoe 6, DFlash2 (#35g)",
        ),
        "32k": _unmeasured_cell(era=E22_ERA),
        "48k": _unmeasured_cell(era=E22_ERA),
        "64k": _unmeasured_cell(era=E22_ERA),
        "128k": _unmeasured_cell(era=E22_ERA),
    }

    return [
        {
            "row_id": "q38fn-hybrid-mi210-16t-e22",
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (125B)",
            "topology": "Hybrid MI210 + Node 0 16T (cores 0-15)",
            "era": E22_ERA,
            "regime": "served_mtp_ncmoe10_cache6g",
            "cells": hybrid16_cells,
        },
        {
            "row_id": "q38fn-hybrid-mi210-48t-e22-ref",
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (125B)",
            "topology": "Hybrid MI210 + 48T (cores 0-47, comparator)",
            "era": E22_ERA,
            "regime": "served_dflash2_ncmoe6",
            "cells": hybrid48_cells,
        },
    ]


def _format_cell(cell: dict[str, Any]) -> str:
    if cell["status"] in (UNMEASURED_E22, UNMEASURED_PRE_RESET):
        return f"`{cell['status']}`"
    pp = f"{cell['pp_tps']:.1f}" if cell["pp_tps"] is not None else "n/a"
    tg = f"{cell['tg_tps']:.2f}" if cell["tg_tps"] is not None else "n/a"
    tag = ""
    if cell["status"] == "MEASURED_APPROX_DEPTH" and cell.get("prompt_n"):
        tag = f" (p={cell['prompt_n']})"
    return f"{pp} / {tg}{tag}"


def render_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Topology",
        "Era",
        "1k (pp / tg)",
        "16k (pp / tg)",
        "32k (pp / tg)",
        "48k (pp / tg)",
        "64k (pp / tg)",
        "128k (pp / tg)",
        "Commits / Binaries",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        commits = sorted(
            {
                f"{c['source_commit']} (`{c['binary_id']}`)"
                for c in row["cells"].values()
                if c.get("source_commit") and c.get("binary_id")
            }
        )
        commit_str = "; ".join(commits) if commits else "—"
        vals = [
            row["model"],
            row["topology"],
            f"`{row['era']}`",
            *(_format_cell(row["cells"][d]) for d in TARGET_DEPTHS),
            commit_str,
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def assemble_envelope(research_root: Path = DEFAULT_RESEARCH_ROOT) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rows.extend(_build_q38fn_cpu_48t_e22_rows(research_root))
    rows.append(_build_q38fn_cpu_96t_e22_row(research_root))
    rows.extend(_build_q38fn_pre_reset_rows(research_root))
    rows.extend(_build_a3b_cpu_rows(research_root))
    rows.extend(_build_27b_mi210_rows(research_root))
    rows.extend(_build_q38fn_hybrid_rows(research_root))

    e22_measured = 0
    e22_unmeasured = 0
    total_cells = 0
    for row in rows:
        for cell in row["cells"].values():
            total_cells += 1
            if row["era"] == E22_ERA:
                if cell["status"] == UNMEASURED_E22:
                    e22_unmeasured += 1
                else:
                    e22_measured += 1

    markdown_table = render_markdown_table(rows)

    return {
        "schema": "epyc.depth_env_1_envelope.v1",
        "task_id": "DEPTH-ENV-1",
        "handoff_ref": "handoffs/active/cpu-decode-roofline-program.md:165",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_constraints": {
            "zero_gpu_touches": True,
            "zero_live_inference": True,
            "table_only_no_flag_changes": True,
            "eras_explicitly_separated": True,
        },
        "authoritative_cpu_era": E22_ERA,
        "historical_reference_eras": [PRE_RESET_ERA, PRE_E22_GPU_ERA],
        "target_depths": list(TARGET_DEPTHS),
        "models_under_launch_flag_exploration": [
            "Qwen3.8-Flash-Next 125B CPU 48T/96T",
            "Qwen3.6-35B-A3B CPU 24T/48T",
            "Qwen3.8-27B Q8_0 MI210",
            "Qwen3.8-Flash-Next Hybrid MI210+16T",
        ],
        "source_lineage_notes": {
            "kvu_12_6_status": (
                "KVU-12.6 (handoffs/active/kv-cache-program.md:693) remains open with no "
                "completed E22 depth throughput receipt; docs/reports/kv-cache/kvu126-* retain "
                "prep/impact/gauge-custody records only."
            ),
            "q38fn_depth_record_20261020": (
                "repos/epyc-inference-research/data/q38fn-threads-depth-20261020/summary.json "
                "covers 512/8192/32768/65536/131072 on cpu-20261004-b0ba1d427 and is isolated "
                "under explicit era pre-reset-20261020 (quarantined from E22 comparisons)."
            ),
            "vkq2_16k_64k_reference": (
                "Pre-reset CPU-FA-VKQ-2 (2026-11-04) measured 16k/64k hybrid vs legacy CPU FA "
                "on pre-reset DDR5; superseded under E22 by POST1129-IQK-FA-Q38FN-NODES23.json "
                "and Q38FN-DRAFT-FA-WINDOW.json."
            ),
        },
        "summary": {
            "row_count": len(rows),
            "total_cells": total_cells,
            "e22_measured_cells": e22_measured,
            "e22_unmeasured_cells": e22_unmeasured,
        },
        "rows": rows,
        "markdown_table": markdown_table,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Assemble DEPTH-ENV-1 context-depth throughput envelope JSON."
    )
    parser.add_argument(
        "--research-root",
        type=Path,
        default=DEFAULT_RESEARCH_ROOT,
        help="Path to epyc-inference-research root",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    payload = assemble_envelope(args.research_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote DEPTH-ENV-1 envelope to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
