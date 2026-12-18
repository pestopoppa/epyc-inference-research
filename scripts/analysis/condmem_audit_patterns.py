#!/usr/bin/env python3
"""Clean-room conditional-memory (CHORUS-style) audit gates for DS41F.

No CHORUS code is copied; all gates are fail-closed (missing evidence => fail).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ENGRAM_CPP = Path("/mnt/raid0/llm/llama.cpp/src/llama-dsv41-engram.cpp")
LONG_DIGITS = re.compile(r"\d{12,19}")
REQUIRED_COUNTERS = ("n_calls", "n_rows", "n_bytes_src", "us_span_ith0",
                     "us_cpu", "minflt", "majflt")
SIM_CACHE_CAPS = ("4K", "64K", "1M", "4M")


def _res(gate: str, failures: list[str], **details) -> dict:
    return {"gate": gate, "passed": not failures, "failures": failures, **details}


# ---- (a) residency & bytes -------------------------------------------------
def chorus_bytes_per_token(reads_per_tok: int = 7, scalars: int = 320) -> int:
    return scalars * 2  # FP16 -> 640 B/tok


def ple_bank_params_millions(tables: int = 5, rows: int = 5_242_880, width: int = 48) -> float:
    return round(tables * rows * width / 1e6, 3)


def audit_residency_and_bytes(plan: dict) -> dict:
    f: list[str] = []
    if plan.get("uses_nn_embedding") and plan.get("model_to_device") and not plan.get("real_cpu_offload"):
        f.append("simulated prefetch: nn.Embedding + model.to(device) without real CPU offload")
    if plan.get("fsdp_strategy") in ("FULL_SHARD", "HYBRID_SHARD") and not plan.get("real_cpu_offload"):
        f.append("FSDP FULL_SHARD/HYBRID_SHARD without real CPU offload is not residency evidence")
    meas = plan.get("measured") or {}
    for k in ("minflt", "majflt", "n_bytes_src"):
        if meas.get(k) is None:
            f.append(f"missing measured counter {k} (ggml_gather_rows_e4m3_e8m0_prof_read)")
    claimed = plan.get("claimed_bytes_per_tok")
    if claimed is None:
        f.append("missing claimed payload bytes/tok")
    elif claimed != chorus_bytes_per_token():
        f.append(f"bytes/tok {claimed} != expected {chorus_bytes_per_token()}")
    return _res("residency_and_bytes", f)


# ---- (b) distribution parity ----------------------------------------------
def sigsoftmax_transform(z, alpha: float = 1.0, gamma: float = 0.0):
    import numpy as np
    z = np.asarray(z, dtype=np.float64)
    return z + (-np.logaddexp(0.0, -(alpha * z + gamma)))  # z + logsigmoid


def _softmax(x):
    import numpy as np
    e = np.exp(x - np.max(x))
    return e / e.sum()


def sigsoftmax_shift_stats(alpha: float = 1.0, gamma: float = 0.0, seed: int = 0, n: int = 64) -> dict:
    import numpy as np
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n) * 3.0
    w = sigsoftmax_transform(z, alpha, gamma)
    p, q = _softmax(z), _softmax(w)
    ent = lambda d: float(-(d * np.log(d + 1e-300)).sum())  # noqa: E731
    return {
        "argmax_preserved": bool(np.argmax(z) == np.argmax(w)),
        "rank_preserved": bool((np.argsort(z) == np.argsort(w)).all()),
        "kl_p_q": round(float((p * np.log(p / q)).sum()), 6),
        "max_prob_diff": round(float(np.abs(p - q).max()), 6),
        "entropy_delta": round(ent(q) - ent(p), 6),
    }


def audit_distribution_parity(plan: dict) -> dict:
    f: list[str] = []
    if not plan.get("alpha", 0) > 0:
        f.append("alpha must be > 0 for order preservation")
    if not plan.get("keeps_nonlinear_z_plus_logsigmoid"):
        f.append("serving/rescoring drops nonlinear z+logsigmoid")
    if plan.get("folds_tied_lowrank_input"):
        for k, msg in (("separate_effective_in_out_tables", "no separate effective input/output tables"),
                       ("quant_parity_checked", "no quant parity check"),
                       ("nonlinear_output_metadata", "no nonlinear output metadata")):
            if not plan.get(k):
                f.append(f"folded tied(lambda=0.25)+low-rank input: {msg}")
    stats = sigsoftmax_shift_stats(max(plan.get("alpha", 1.0), 1e-3), plan.get("gamma", 0.0))
    if not (stats["argmax_preserved"] and stats["rank_preserved"]):
        f.append("empirical order preservation failed")
    if not (stats["kl_p_q"] > 0 and stats["max_prob_diff"] > 0):
        f.append("expected nonzero probability shift not observed")
    return _res("distribution_parity", f, stats=stats)


# ---- (c) serving cost ------------------------------------------------------
def sigsoftmax_buffer_gib(rows: int = 1024, vocab: int = 128256) -> float:
    return round(rows * vocab * 4 / 2**30, 3)


def audit_serving_cost_accounting(claim: dict) -> dict:
    f: list[str] = []
    if claim.get("claims_zero_lm_head_overhead"):
        for k, msg in (("accounts_param_growth", "stored param growth (+50.65% on 1B) ignored"),
                       ("accounts_linear_flops", "learned linear FLOPs (+0.91%) ignored"),
                       ("accounts_peak_buffer", "chunked FP32 Sigsoftmax buffer (0.49 GiB) ignored")):
            if not claim.get(k):
                f.append(msg)
    if not claim.get("compute_matched_depth"):
        f.append("depth comparison not compute-matched (24L+250M vs 28L)")
    if claim.get("export_format") != claim.get("documented_format"):
        f.append("exporter format mismatch (torch.save .pt vs documented BF16 safetensors)")
    return _res("serving_cost", f, peak_buffer_gib=sigsoftmax_buffer_gib())


# ---- (d) aggregate means ---------------------------------------------------
def audit_aggregate_task_means(report: dict) -> dict:
    f: list[str] = []
    b, c = report["baseline"], report["candidate"]
    mb, mc = sum(b.values()) / len(b), sum(c.values()) / len(c)
    wins = sum(1 for k in b if c.get(k, -1e9) > b[k])
    if set(b) != set(c):
        f.append("task sets differ")
    if report.get("claims_win") and mc <= mb:
        f.append(f"win claimed on {wins}/{len(b)} tasks but full mean {mb:.2f}->{mc:.2f} does not improve")
    if report.get("reported_n", len(b)) < len(b):
        f.append("report covers a subset of tasks")
    return _res("aggregate_task_means", f, wins=wins, n_tasks=len(b),
                mean_baseline=round(mb, 4), mean_candidate=round(mc, 4))


# ---- (e) license / eval_reference -----------------------------------------
def audit_license_and_eval_reference(repo: dict) -> dict:
    f: list[str] = []
    if not repo.get("has_license"):
        f.append("repository has no LICENSE: no code copying or reproduction claim")
    if repo.get("depends_on_eval_reference") and not repo.get("eval_reference_present"):
        f.append("eval_paper_suite.py depends on missing external eval_reference (paper_eval_reference)")
    return _res("license_eval_reference", f)


# ---- (f) DS41F engram receipts --------------------------------------------
def inspect_dsv41_engram_receipts(path: Path = ENGRAM_CPP) -> dict:
    f: list[str] = []
    try:
        src = Path(path).read_text(errors="replace")
    except OSError as e:
        return _res("dsv41_engram_receipts", [f"cannot read {path}: {e.__class__.__name__}"])
    for tok in ("ggml_gather_rows_e4m3_e8m0_prof_read", "ENGRAM_PROF_CAP_ROWS", *REQUIRED_COUNTERS):
        if tok not in src:
            f.append(f"missing profiler hook {tok}")
    low = src.lower()
    loader = [t for t in ("chorus", "voltron") if t in low]
    if loader:
        f.append(f"unexpected loader reference: {loader}")
    return _res("dsv41_engram_receipts", f, counters=list(REQUIRED_COUNTERS),
                simulated_cache_caps=list(SIM_CACHE_CAPS), chorus_voltron_loader=bool(loader))


# ---- aggregate -------------------------------------------------------------
def build_report() -> dict:
    gates = [
        audit_residency_and_bytes({"uses_nn_embedding": True, "model_to_device": True,
                                   "fsdp_strategy": "FULL_SHARD", "claimed_bytes_per_tok": 640}),
        audit_distribution_parity({"alpha": 1.0, "gamma": 0.0,
                                   "keeps_nonlinear_z_plus_logsigmoid": True}),
        audit_serving_cost_accounting({"claims_zero_lm_head_overhead": True,
                                       "export_format": "pt", "documented_format": "bf16_safetensors"}),
        audit_aggregate_task_means({
            "claims_win": True,
            "baseline": {**{f"task_{i}": 54.0686 for i in range(1, 8)}, "boolq": 60.24},
            "candidate": {**{f"task_{i}": 54.9614 for i in range(1, 8)}, "boolq": 52.63},
        }),
        audit_license_and_eval_reference({"has_license": False, "depends_on_eval_reference": True,
                                          "eval_reference_present": False}),
        inspect_dsv41_engram_receipts(),
    ]
    return {
        "id": "DS41F-CONDMEM-AUDIT-PATTERNS-1",
        "non_goal": "no unlicensed CHORUS code copied; no retraining",
        "reference_numbers": {
            "chorus_bytes_per_tok": chorus_bytes_per_token(),
            "ple_bank_params_millions": ple_bank_params_millions(),
            "param_growth_pct_1b": 50.65, "linear_flops_pct": 0.91,
            "sigsoftmax_buffer_gib": sigsoftmax_buffer_gib(),
            "moe_1b_8task_mean": [54.84, 54.67], "sigsoftmax_142m_8task_mean": [45.17, 44.71],
            "boolq": [60.24, 52.63],
        },
        "gates": gates,
        "note": "example plans are the CHORUS claims; failures are expected and prove fail-closed behaviour",
    }


def render_md(rep: dict) -> str:
    out = [f"# {rep['id']} audit checklist", "", rep["non_goal"], "",
           "| Gate | Passed | Failures |", "|---|---|---|"]
    for g in rep["gates"]:
        out.append(f"| {g['gate']} | {g['passed']} | {'; '.join(g['failures']) or '-'} |")
    out += ["", "## Checklist", ""]
    for t in ("Real residency: measured minflt/majflt/n_bytes_src, not nn.Embedding+to(device)",
              "Folded I/O parity: keep z+logsigmoid(alpha*z+gamma), separate in/out tables, quant parity",
              "Total serving cost: params, FLOPs, 0.49 GiB FP32 buffer, compute-matched depth, export format",
              "Full 8/8 task mean, never k-of-N subsets",
              "LICENSE and eval_reference present before copying/reproducing",
              "Reuse llama-dsv41-engram.cpp profiler receipts; no CHORUS/Voltron loader there"):
        out.append(f"- [ ] {t}")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-json")
    ap.add_argument("--output-md")
    a = ap.parse_args(argv)
    rep = build_report()
    if a.output_json:
        Path(a.output_json).write_text(json.dumps(rep, indent=2) + "\n")
    if a.output_md:
        Path(a.output_md).write_text(render_md(rep))
    if not (a.output_json or a.output_md):
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
