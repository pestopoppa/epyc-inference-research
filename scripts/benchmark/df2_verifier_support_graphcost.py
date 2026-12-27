"""INF50-DF2-VERIFIER-SUPPORT-AND-GRAPHCOST-1: offline, zero-GPU harnesses.

1. Rejection-sampling verifier parity on truncated top-k and retained-unary-tail supports.
2. Malformed draft-row recovery (NaN/Inf/negative/zero-sum rows after a valid row 0).
3. Static dflash.cpp encoder temp-storage census (injectable source text).
4. SpecFit cycle-cost model keyed by physical batch shape / graph bucket / sunk draft latency.
   The dynamic AdaptiveVerificationManager is a separate mechanism and is NOT attributed to vllm#720.
Never mutates llama.cpp; reads source only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

DFLASH_CPP = Path("/mnt/raid0/llm/llama.cpp/src/models/dflash.cpp")
CENSUS_LINES = (690, 716)
ATTRIBUTION_NOTE = ("AdaptiveVerificationManager is dynamic local logic; not attributed to vllm#720 "
                    "(which covers only the static SpecFit-style depth cost model).")


# ---------------------------------------------------------------- 1. verifier parity
def truncate_topk(p: list[float], k: int, keep_unary_tail: bool) -> list[float]:
    """Top-k support. keep_unary_tail: tail mass kept, spread uniformly over tail tokens (unary tail)."""
    n = len(p)
    order = sorted(range(n), key=lambda i: (-p[i], i))
    top, tail = order[:k], order[k:]
    out = [0.0] * n
    if keep_unary_tail and tail:
        tm = sum(p[i] for i in tail)
        for i in top:
            out[i] = p[i]
        for i in tail:
            out[i] = tm / len(tail)
        return out
    z = sum(p[i] for i in top)
    for i in top:
        out[i] = p[i] / z
    return out


def verify_output_distribution(p: list[float], q_sample: list[float], q_verify: list[float]) -> dict:
    """Exact output law of one rejection-sampling step. Draft ~ q_sample, verifier uses q_verify."""
    n = len(p)
    acc = [min(1.0, p[x] / q_verify[x]) if q_verify[x] > 0 else 0.0 for x in range(n)]
    reject = sum(q_sample[x] * (1 - acc[x]) for x in range(n))
    resid = [max(p[x] - q_verify[x], 0.0) for x in range(n)]
    rz = sum(resid)
    resid = [r / rz for r in resid] if rz > 0 else list(p)
    out = [q_sample[x] * acc[x] + reject * resid[x] for x in range(n)]
    accepted_mass = sum(q_sample[x] * acc[x] for x in range(n))
    return {"out": out, "reject_mass": reject, "accepted_mass": accepted_mass,
            "mass_residual": abs(accepted_mass + reject - 1.0),
            "tv": 0.5 * sum(abs(out[x] - p[x]) for x in range(n))}


def parity_report(p: list[float], k: int) -> dict:
    rep = {}
    for name, tail in (("topk", False), ("unary_tail", True)):
        q = truncate_topk(p, k, tail)
        ok = verify_output_distribution(p, q, q)
        # bias: sampled from truncated q but verified against the full target-shaped proposal
        biased = verify_output_distribution(p, q, list(p))
        rep[name] = {"tv_consistent": ok["tv"], "mass_residual": ok["mass_residual"],
                     "tv_mismatched_verify": biased["tv"],
                     "truncation_bias_detected": biased["tv"] > 1e-9}
    # unary tail should leave tail tokens reachable; plain top-k must zero them
    q_top = truncate_topk(p, k, False)
    rep["topk"]["unreachable_tokens"] = sum(1 for x in q_top if x == 0.0)
    rep["unary_tail"]["unreachable_tokens"] = sum(1 for x in truncate_topk(p, k, True) if x == 0.0)
    return rep


# ---------------------------------------------------------------- 2. malformed rows
def classify_row(row: list[float]) -> str:
    if any(math.isnan(x) for x in row):
        return "nan"
    if any(math.isinf(x) for x in row):
        return "inf"
    if any(x < 0 for x in row):
        return "negative"
    if sum(row) <= 0:
        return "zero_sum"
    return "ok"


def verify_chain(tokens: list[int], q_rows: list[list[float]], p_rows: list[list[float]],
                 uniforms: list[float]) -> dict:
    """Sequential verification. A malformed draft row at position i ends acceptance there; the
    emitted token is the deterministic argmax of the target row (lowest index on ties). Positions < i untouched."""
    accepted: list[int] = []
    events = []
    for i, tok in enumerate(tokens):
        status = classify_row(q_rows[i])
        if status != "ok":
            fb = max(range(len(p_rows[i])), key=lambda j: (p_rows[i][j], -j))
            events.append({"pos": i, "status": status, "action": "fallback_argmax"})
            return {"accepted": accepted, "emitted": fb, "events": events, "fallback": True}
        z = sum(q_rows[i])
        q = q_rows[i][tok] / z
        a = min(1.0, p_rows[i][tok] / q) if q > 0 else 0.0
        if uniforms[i] < a:
            accepted.append(tok)
            continue
        resid = [max(p_rows[i][j] - q_rows[i][j] / z, 0.0) for j in range(len(p_rows[i]))]
        rz = sum(resid)
        src = resid if rz > 0 else p_rows[i]
        events.append({"pos": i, "status": "rejected", "action": "residual_argmax"})
        return {"accepted": accepted, "emitted": max(range(len(src)), key=lambda j: (src[j], -j)),
                "events": events, "fallback": False}
    return {"accepted": accepted, "emitted": None, "events": events, "fallback": False}


# ---------------------------------------------------------------- 3. encoder census
def census_dflash_encoder(source: str | None = None, path: Path = DFLASH_CPP,
                          lines: tuple[int, int] = CENSUS_LINES) -> list[dict]:
    text = source if source is not None else path.read_text()
    all_lines = text.splitlines()
    lo, hi = lines
    findings = []
    rules = [
        (r"ggml_reshape_\dd", "view_only", "reshape is a view; no temp copy"),
        (r"ggml_rms_norm\(", "temp_buffer", "rms_norm output allocates a new intermediate"),
        (r"ggml_mul\(", "temp_buffer", "mul output allocates an intermediate (aux_norm broadcast)"),
        (r"build_lora_mm\(\s*model\.fc\b", "unsplit_weight",
         "model.fc is a single unsplit projection; output intermediate sized n_embd x n_tokens, "
         "LoRA path adds a second temp when an adapter is active"),
        (r"build_norm\(", "temp_buffer", "norm output intermediate"),
        (r"ggml_cpy\(", "explicit_copy", "explicit copy into dev_inject view"),
    ]
    for no in range(lo, min(hi, len(all_lines)) + 1):
        ln = all_lines[no - 1]
        for pat, kind, why in rules:
            if re.search(pat, ln):
                findings.append({"line": no, "kind": kind, "reason": why, "code": ln.strip()})
    findings.append({"line": lo, "kind": "summary",
                     "reason": "temp_buffers=%d unsplit=%d copies=%d" % tuple(
                         sum(1 for f in findings if f["kind"] == k)
                         for k in ("temp_buffer", "unsplit_weight", "explicit_copy")),
                     "code": ""})
    return findings


# ---------------------------------------------------------------- 4. cycle-cost model
@dataclass(frozen=True)
class CycleShape:
    n_seq: int
    depth: int
    verify_batch: int      # physical tokens in the verify ubatch = n_seq * (depth + 1)
    graph_bucket: int      # graph-cache bucket key (next pow2 of physical batch)


def graph_bucket(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def cycle_shape(n_seq: int, depth: int) -> CycleShape:
    pb = n_seq * (depth + 1)
    return CycleShape(n_seq, depth, pb, graph_bucket(pb))


def select_depth(accept: list[float], costs: list[float], d0_sunk: float, n_seq: int = 1,
                 cumulative: bool = True) -> dict:
    """Maximize expected tokens / cost per cycle. costs[d] = relative verify cost at depth d;
    d0_sunk is paid regardless of depth (already spent), so it does not move the argmax
    but must be present in the rate."""
    best_d, best_rate, surv, exp_tok, rows = 0, -1.0, 1.0, 1.0, []
    for d in range(len(costs)):
        if d > 0:
            p = accept[d - 1]
            surv = surv * p if cumulative else p
            exp_tok += surv
        rate = exp_tok / (costs[d] + d0_sunk)
        sh = cycle_shape(n_seq, d)
        rows.append({"depth": d, "exp_tokens": exp_tok, "rate": rate, **asdict(sh)})
        if rate > best_rate:
            best_d, best_rate = d, rate
    return {"best_depth": best_d, "best_rate": best_rate, "rows": rows,
            "d0_sunk": d0_sunk, "note": ATTRIBUTION_NOTE}


def fixtures() -> list[dict]:
    return [
        {"name": "high_accept", "accept": [0.9, 0.85, 0.8, 0.7], "costs": [1.0, 1.1, 1.2, 1.3, 1.4], "d0_sunk": 0.2, "n_seq": 1},
        {"name": "low_accept", "accept": [0.4, 0.2, 0.1, 0.05], "costs": [1.0, 1.4, 1.8, 2.2, 2.6], "d0_sunk": 0.2, "n_seq": 2},
        {"name": "bucket_cross", "accept": [0.8, 0.7, 0.6], "costs": [1.0, 1.1, 1.2, 1.3], "d0_sunk": 0.0, "n_seq": 3},
    ]


# ---------------------------------------------------------------- CLI
def run_all(source_path: Path = DFLASH_CPP) -> dict:
    p = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.02]
    out = {"parity": parity_report(p, 3), "attribution_note": ATTRIBUTION_NOTE,
           "cycle_fixtures": [{"name": f["name"], **select_depth(f["accept"], f["costs"], f["d0_sunk"], f["n_seq"])}
                              for f in fixtures()]}
    out["encoder_census"] = census_dflash_encoder(path=source_path) if source_path.exists() else []
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dflash-cpp", type=Path, default=DFLASH_CPP)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = run_all(a.dflash_cpp)
    txt = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(txt)
    else:
        print(txt)
    bad = [k for k, v in res["parity"].items() if v["tv_consistent"] > 1e-9]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
