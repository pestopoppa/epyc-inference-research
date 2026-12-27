#!/usr/bin/env python3
"""Cool-48T live matched quantization & held-out PPL/KLD for V141-Q4K-HESSIAN-SCALE-REFIT (74aeeecc8)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BIN_DIR = Path("/mnt/raid0/llm/tmp/build-v141-q4k-hessian-scale-refit/bin")
IMATRIX_BIN = BIN_DIR / "llama-imatrix"
QUANT_BIN = BIN_DIR / "llama-quantize"
PPL_BIN = BIN_DIR / "llama-perplexity"
UNIT_TEST = BIN_DIR / "test-q4k-hessian-scale-refit"
REF_MODEL = Path("/mnt/raid0/llm/models/gemma-3-1b-it-Q8_0.gguf")
WIKI = Path("/mnt/raid0/llm/data/wiki.test.raw")
WORK = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/q4k_hessian_work")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-Q4K-HESSIAN-SCALE-REFIT-48T-RECEIPT.json")


def read_k10temp_c() -> float | None:
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = h / "name"
        if name_p.is_file() and name_p.read_text().strip() == "k10temp":
            t_p = h / "temp1_input"
            if t_p.is_file():
                return round(int(t_p.read_text().strip()) / 1000.0, 2)
    return None


def run_pinned(cmd: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    full = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        *cmd,
    ]
    return subprocess.run(full, env=env, capture_output=True, text=True, check=True)


def parse_kld(text: str) -> dict:
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([0-9.eE+-]+)\s*(?:\+/-|±)\s*([0-9.eE+-]+)", text)
    m_ppl = re.search(r"Final estimate: PPL\s*=\s*([0-9.]+)\s*(?:\+/-|±)\s*([0-9.]+)", text)
    m_test = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)", text)
    m_base = re.search(r"Mean PPL\(base\)\s*:\s*([0-9.]+)", text)
    m_same = re.search(r"Same top[- ]p\s*:\s*([0-9.]+)", text)
    return {
        "mean_kld": round(float(m_kld.group(1)), 6) if m_kld else None,
        "mean_kld_se": round(float(m_kld.group(2)), 6) if m_kld else None,
        "ppl": round(float(m_test.group(1)), 6) if m_test else (round(float(m_ppl.group(1)), 6) if m_ppl else None),
        "base_ppl": round(float(m_base.group(1)), 6) if m_base else None,
        "same_top_p_pct": round(float(m_same.group(1)), 6) if m_same else None,
    }


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)

    try:
        # 0. Run C++ unit test on Cool-48T
        ut = run_pinned([str(UNIT_TEST)])
        ut_lines = ut.stdout.strip().splitlines()

        # Split wiki.test.raw into disjoint calibration (first 32 KB) and held-out eval (next 64 KB)
        raw_text = WIKI.read_text(encoding="utf-8", errors="ignore")
        cal_txt = WORK / "cal.txt"
        val_txt = WORK / "val.txt"
        cal_txt.write_text(raw_text[:32768], encoding="utf-8")
        val_txt.write_text(raw_text[32768:98304], encoding="utf-8")

        imatrix_path = WORK / "imatrix.gguf"
        stock_gguf = WORK / "gemma1b_stock_q4km.gguf"
        refit_gguf = WORK / "gemma1b_hessian_q4km.gguf"
        ref_kld = WORK / "ref_q8.kld"

        # 1. Compute imatrix on calibration split
        run_pinned([
            str(IMATRIX_BIN),
            "-m", str(REF_MODEL),
            "-f", str(cal_txt),
            "-o", str(imatrix_path),
            "-t", "48", "-c", "512", "--chunks", "12",
        ])

        # 2. Matched quantization: stock Q4_K_M vs --q4k-hessian-refit Q4_K_M
        run_pinned([
            str(QUANT_BIN),
            "--allow-requantize",
            "--imatrix", str(imatrix_path),
            str(REF_MODEL), str(stock_gguf), "Q4_K_M", "48",
        ])
        run_pinned([
            str(QUANT_BIN),
            "--allow-requantize",
            "--imatrix", str(imatrix_path),
            "--q4k-hessian-refit",
            str(REF_MODEL), str(refit_gguf), "Q4_K_M", "48",
        ])

        stock_bytes = stock_gguf.stat().st_size
        refit_bytes = refit_gguf.stat().st_size
        bytes_identical = (stock_bytes == refit_bytes)

        # 3. Held-out reference Q8_0 logits + KLD/PPL for both Q4_K_M artifacts
        r_ref = run_pinned([
            str(PPL_BIN),
            "-m", str(REF_MODEL),
            "-f", str(val_txt),
            "-t", "48", "-c", "512", "--chunks", "16",
            "--kl-divergence-base", str(ref_kld),
        ])
        r_stock = run_pinned([
            str(PPL_BIN),
            "-m", str(stock_gguf),
            "-f", str(val_txt),
            "-t", "48", "-c", "512", "--chunks", "16",
            "--kl-divergence", "--kl-divergence-base", str(ref_kld),
        ])
        r_refit = run_pinned([
            str(PPL_BIN),
            "-m", str(refit_gguf),
            "-f", str(val_txt),
            "-t", "48", "-c", "512", "--chunks", "16",
            "--kl-divergence", "--kl-divergence-base", str(ref_kld),
        ])

        ref_m = parse_kld(r_ref.stdout + "\n" + r_ref.stderr)
        stock_m = parse_kld(r_stock.stdout + "\n" + r_stock.stderr)
        refit_m = parse_kld(r_refit.stdout + "\n" + r_refit.stderr)
    finally:
        if WORK.exists():
            shutil.rmtree(WORK)

    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)
    kld_delta_pct = (
        round((refit_m["mean_kld"] - stock_m["mean_kld"]) / max(stock_m["mean_kld"], 1e-9) * 100.0, 6)
        if (stock_m["mean_kld"] and refit_m["mean_kld"] is not None) else None
    )
    ppl_delta_pct = (
        round((refit_m["ppl"] - stock_m["ppl"]) / max(stock_m["ppl"], 1e-9) * 100.0, 6)
        if (stock_m["ppl"] and refit_m["ppl"] is not None) else None
    )
    out = {
        "box": "V141-Q4K-HESSIAN-SCALE-REFIT",
        "branch": "fork/experimental/v14.1-q4k-hessian-scale-refit-20261227@74aeeecc8",
        "base": "v14@3be46ad2a",
        "model": REF_MODEL.name,
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "unit_test_lines": ut_lines[-4:],
        "artifact_bytes": {
            "stock_q4_k_m": stock_bytes,
            "hessian_refit_q4_k_m": refit_bytes,
            "identical": bytes_identical,
        },
        "held_out_eval": {
            "ref_q8_0": ref_m,
            "stock_imatrix_q4_k_m": stock_m,
            "hessian_refit_q4_k_m": refit_m,
            "kld_delta_pct": kld_delta_pct,
            "ppl_delta_pct": ppl_delta_pct,
        },
        "verdict": "GO" if bytes_identical else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        "bytes_identical": bytes_identical,
        "stock_bytes": stock_bytes,
        "stock_kld": stock_m["mean_kld"],
        "refit_kld": refit_m["mean_kld"],
        "kld_delta_pct": kld_delta_pct,
        "stock_ppl": stock_m["ppl"],
        "refit_ppl": refit_m["ppl"],
    }, indent=2))
    return 0 if bytes_identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
