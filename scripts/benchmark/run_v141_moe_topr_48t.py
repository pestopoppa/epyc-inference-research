#!/usr/bin/env python3
"""Cool-48T live KLD + decode cost verification for V141-MOE-TOPR (8ab5b46ff, Nodes 2+3 48-95, HIP_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

BIN_DIR = Path("/mnt/raid0/llm/tmp/build-v141-moe-topr/bin")
PPL_BIN = BIN_DIR / "llama-perplexity"
COMP_BIN = BIN_DIR / "llama-completion"
MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
WIKI = Path("/mnt/raid0/llm/data/wiki.test.raw")
REF_KLD = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/moe_topr_ref.kld")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-MOE-TOPR-48T-RECEIPT.json")


def read_k10temp_c() -> float | None:
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = h / "name"
        if name_p.is_file() and name_p.read_text().strip() == "k10temp":
            t_p = h / "temp1_input"
            if t_p.is_file():
                return round(int(t_p.read_text().strip()) / 1000.0, 2)
    return None


def run_pinned(cmd: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    if extra_env:
        env.update(extra_env)
    full = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        *cmd,
    ]
    return subprocess.run(full, env=env, capture_output=True, text=True, check=True)


def parse_kld_output(text: str) -> dict:
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([0-9.eE+-]+)\s*(?:\+/-|±)\s*([0-9.eE+-]+)", text)
    m_ppl = re.search(r"Final estimate: PPL\s*=\s*([0-9.]+)\s*(?:\+/-|±)\s*([0-9.]+)", text)
    m_test_ppl = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)", text)
    m_base_ppl = re.search(r"Mean PPL\(base\)\s*:\s*([0-9.]+)", text)
    m_same = re.search(r"Same top[- ]p\s*:\s*([0-9.]+)", text)
    return {
        "mean_kld": round(float(m_kld.group(1)), 6) if m_kld else None,
        "mean_kld_se": round(float(m_kld.group(2)), 6) if m_kld else None,
        "ppl": round(float(m_test_ppl.group(1)), 6) if m_test_ppl else (round(float(m_ppl.group(1)), 6) if m_ppl else None),
        "base_ppl": round(float(m_base_ppl.group(1)), 6) if m_base_ppl else None,
        "same_top_p_pct": round(float(m_same.group(1)), 6) if m_same else None,
    }


def parse_decode_ts(text: str) -> dict:
    # llama_perf_context_print: eval time = ... ( 25.43 tokens per second)
    m_eval = re.search(r"eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*runs.*?([0-9.]+)\s*tokens per second", text)
    m_pp = re.search(r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens.*?([0-9.]+)\s*tokens per second", text)
    return {
        "decode_tokens": int(m_eval.group(1)) if m_eval else 0,
        "decode_ts": round(float(m_eval.group(2)), 6) if m_eval else 0.0,
        "prompt_tokens": int(m_pp.group(1)) if m_pp else 0,
        "prompt_ts": round(float(m_pp.group(2)), 6) if m_pp else 0.0,
    }


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()

    if REF_KLD.exists():
        REF_KLD.unlink()

    try:
        # 1. Save Q8_0 reference logits (6 chunks x 512 tokens = 3072 tokens)
        r_ref = run_pinned([
            str(PPL_BIN),
            "-m", str(MODEL),
            "-f", str(WIKI),
            "-t", "48", "-c", "512", "--chunks", "6",
            "--no-repack",
            "--kl-divergence-base", str(REF_KLD),
        ], {"LLAMA_MOE_TOPR_PROBE": "0"})
        ref_metrics = parse_kld_output(r_ref.stdout + "\n" + r_ref.stderr)

        kld_arms = {}
        for r_val in [0, 1, 2]:
            env = {
                "LLAMA_MOE_TOPR_PROBE": "1",
                "LLAMA_MOE_TOPR_R": str(r_val),
                "LLAMA_MOE_TOPR_HIGH": "q8_0",
                "LLAMA_MOE_TOPR_LOW": "q2_k",
            }
            r = run_pinned([
                str(PPL_BIN),
                "-m", str(MODEL),
                "-f", str(WIKI),
                "-t", "48", "-c", "512", "--chunks", "6",
                "--no-repack",
                "--kl-divergence",
                "--kl-divergence-base", str(REF_KLD),
            ], env)
            kld_arms[f"r{r_val}"] = parse_kld_output(r.stdout + "\n" + r.stderr)

        # 2. Measure Cool-48T CPU decode cost (2 runs per arm)
        prompt = "Explain why mixture-of-experts models concentrate token mass on the top routed experts:"
        decode_arms = {}
        configs = [
            ("q8_0_ref", {"LLAMA_MOE_TOPR_PROBE": "0"}),
            ("r0_uncorrected_q2k", {"LLAMA_MOE_TOPR_PROBE": "1", "LLAMA_MOE_TOPR_R": "0", "LLAMA_MOE_TOPR_HIGH": "q8_0", "LLAMA_MOE_TOPR_LOW": "q2_k"}),
            ("r1_topr_q8_q2k", {"LLAMA_MOE_TOPR_PROBE": "1", "LLAMA_MOE_TOPR_R": "1", "LLAMA_MOE_TOPR_HIGH": "q8_0", "LLAMA_MOE_TOPR_LOW": "q2_k"}),
            ("r2_topr_q8_q2k", {"LLAMA_MOE_TOPR_PROBE": "1", "LLAMA_MOE_TOPR_R": "2", "LLAMA_MOE_TOPR_HIGH": "q8_0", "LLAMA_MOE_TOPR_LOW": "q2_k"}),
        ]
        for name, env in configs:
            samples = []
            for _ in range(2):
                rc = run_pinned([
                    str(COMP_BIN),
                    "-m", str(MODEL),
                    "-t", "48", "-tb", "48", "-c", "1024",
                    "--no-repack",
                    "-p", prompt, "-n", "64",
                    "--temp", "0", "--top-k", "1", "-s", "42",
                    "--no-conversation", "--simple-io",
                ], env)
                samples.append(parse_decode_ts(rc.stdout + "\n" + rc.stderr)["decode_ts"])
            decode_arms[name] = {
                "samples_ts": samples,
                "median_ts": round(statistics.median(samples), 6),
            }
    finally:
        if REF_KLD.exists():
            REF_KLD.unlink()

    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)

    kld_r0 = kld_arms["r0"]["mean_kld"]
    kld_r1 = kld_arms["r1"]["mean_kld"]
    kld_r2 = kld_arms["r2"]["mean_kld"]
    r1_kld_red_pct = round((kld_r0 - kld_r1) / max(kld_r0, 1e-9) * 100.0, 6) if (kld_r0 and kld_r1 is not None) else None
    r2_kld_red_pct = round((kld_r0 - kld_r2) / max(kld_r0, 1e-9) * 100.0, 6) if (kld_r0 and kld_r2 is not None) else None
    d_r0 = decode_arms["r0_uncorrected_q2k"]["median_ts"]
    d_r1 = decode_arms["r1_topr_q8_q2k"]["median_ts"]
    d_r2 = decode_arms["r2_topr_q8_q2k"]["median_ts"]
    r1_cost_pct = round((d_r1 - d_r0) / max(d_r0, 1e-9) * 100.0, 6)
    r2_cost_pct = round((d_r2 - d_r0) / max(d_r0, 1e-9) * 100.0, 6)

    passed = (r1_kld_red_pct is not None and r1_kld_red_pct > 25.0 and d_r1 > 0.0)
    out = {
        "box": "V141-MOE-TOPR",
        "branch": "fork/experimental/v14.1-moe-topr-20261227@b07928bfc",
        "base": "v14@3be46ad2a",
        "model": MODEL.name,
        "corpus": "wiki.test.raw (6 chunks x 512 tok = 3072 tok)",
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "ref_q8_0": ref_metrics,
        "kld_arms": kld_arms,
        "decode_48t_arms": decode_arms,
        "summary": {
            "r0_mean_kld": kld_r0,
            "r1_mean_kld": kld_r1,
            "r2_mean_kld": kld_r2,
            "r1_kld_reduction_pct": r1_kld_red_pct,
            "r2_kld_reduction_pct": r2_kld_red_pct,
            "r0_decode_ts": d_r0,
            "r1_decode_ts": d_r1,
            "r2_decode_ts": d_r2,
            "r1_decode_delta_pct": r1_cost_pct,
            "r2_decode_delta_pct": r2_cost_pct,
        },
        "verdict": "GO" if passed else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        **out["summary"],
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
