#!/usr/bin/env python3
"""RCO tensor-allocation prior table (QUANT-RCO-PRIOR-AND-Q38FN-CODER-1, Part 1).

Emits schema ``epyc.rco_prior_table.v1`` (sibling of epyc.gguf_recipe_scorer.v1,
consumed as GGUF-RECIPE-REFTRACES priors) plus Q38FN-Coder metadata validation
and a fail-closed role-gated A/B verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

SCHEMA_VERSION = "epyc.rco_prior_table.v1"
COMPAT_SCHEMA = "epyc.gguf_recipe_scorer.v1"

DS41F_PATH = Path("/mnt/raid0/llm/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/"
                  "tensor-allocation/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M.rco-allocation.txt")
Q38FN_PATH = Path("/mnt/raid0/llm/tmp/s1_q38fn_coder_run/tensor-allocation/"
                  "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.rco-allocation.txt")
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data/2026-12-25/rco_tensor_allocation_priors.json"

# nominal ggml bits per weight (precision ordering)
BPW = {"IQ1_S": 1.5625, "IQ1_M": 1.75, "Q2_0": 2.0, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125,
       "IQ2_S": 2.5625, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "IQ4_XS": 4.25, "IQ4_NL": 4.5,
       "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5, "F16": 16.0, "BF16": 16.0, "F32": 32.0}

# GLM-5.4 schedules (w0m.md): blocks at the (low, high) type per projection group
GLM54 = {
    "IQ1_M": {"routed_blocks": 75, "tensors": 1501, "low": "IQ1_M", "high": "IQ2_XXS",
              "gate_up": [53, 22], "down": [44, 31], "expert_budget_gb": 167.98},
    "IQ2_XXS": {"routed_blocks": 75, "tensors": 1501, "low": "IQ2_XXS", "high": "IQ2_XS",
                "gate_up": [54, 21], "down": [42, 33], "expert_budget_gb": 194.41},
}

_LINE = re.compile(r"^(?P<name>[^\s:\[]+)(?:\[(?P<idx>\d+)\])?:\s*(?P<type>\S*)\s*$")
_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")


def parse_allocation(text: str) -> dict:
    """Parse an rco-allocation dump. Returns tensors{name:type}, experts{name:{idx:type}}, header{}."""
    tensors, experts, header = {}, {}, {}
    for raw in text.splitlines():
        if raw.startswith("#"):
            m = re.match(r"#\s*(Tensor count|Experts|Target[^:]*|Quant-type counts):\s*(.*)", raw)
            if m:
                header[m.group(1)] = m.group(2).strip()
            continue
        if not raw.strip():
            continue
        m = _LINE.match(raw)
        if not m:
            raise ValueError(f"unparseable allocation line: {raw!r}")
        if m.group("idx") is not None:
            experts.setdefault(m.group("name"), {})[int(m.group("idx"))] = m.group("type")
        else:
            tensors[m.group("name")] = m.group("type")
    return {"tensors": tensors, "experts": experts, "header": header}


def parse_file(path: Path) -> dict:
    return parse_allocation(Path(path).read_text())


def _layers(tensors: dict, suffix: str) -> dict:
    out = {}
    for n, t in tensors.items():
        m = _BLK.match(n)
        if m and m.group(2) == suffix:
            out[int(m.group(1))] = t
    return out


def check_gate_up_tied(tensors: dict) -> dict:
    g, u = _layers(tensors, "ffn_gate_exps.weight"), _layers(tensors, "ffn_up_exps.weight")
    layers = sorted(set(g) | set(u))
    tied = [l for l in layers if g.get(l) is not None and g.get(l) == u.get(l)]
    return {"layers": len(layers), "tied": len(tied), "fraction": (len(tied) / len(layers)) if layers else 0.0,
            "invariant_holds": bool(layers) and len(tied) == len(layers)}


def down_vs_gate_up(tensors: dict) -> dict:
    g, d = _layers(tensors, "ffn_gate_exps.weight"), _layers(tensors, "ffn_down_exps.weight")
    gb = sum(BPW[t] for t in g.values()) / len(g)
    db = sum(BPW[t] for t in d.values()) / len(d)
    base = min(BPW[t] for t in list(g.values()) + list(d.values()))
    g_hi = sum(BPW[t] > base for t in g.values())
    d_hi = sum(BPW[t] > base for t in d.values())
    return {"gate_up_mean_bpw": gb, "down_mean_bpw": db, "gate_up_high_blocks": g_hi,
            "down_high_blocks": d_hi, "mean_bpw_invariant_holds": db > gb,
            "invariant_holds": d_hi > g_hi and db > gb}


def final_block_precision(tensors: dict) -> dict:
    g, d = _layers(tensors, "ffn_gate_exps.weight"), _layers(tensors, "ffn_down_exps.weight")
    score = {l: BPW[g[l]] * 2 + BPW[d[l]] for l in g if l in d}
    last = max(score)
    return {"final_block": last, "final_score": score[last], "max_score": max(score.values()),
            "invariant_holds": score[last] >= max(score.values())}


def check_dense_floor(tensors: dict) -> dict:
    """DS41F dense floor. Returns per-rule violations."""
    def under(rule_sfx, floor):
        bad = []
        for n, t in tensors.items():
            m = _BLK.match(n)
            if m and any(m.group(2) == s for s in rule_sfx) and BPW[t] < BPW[floor]:
                bad.append(n)
        return bad
    def not_bf16(pred):
        return [n for n, t in tensors.items() if pred(n) and t != "BF16"]
    v = {
        "q8_floor": under(["attn_kv.weight", "attn_q_a.weight"], "Q8_0"),
        "q5k_floor": under(["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                            "attn_q_b.weight", "attn_output_a.weight", "attn_output_b.weight"], "Q5_K"),
        "bf16_required": not_bf16(lambda n: n.endswith("ffn_gate_inp.weight")
                                  or ".indexer." in n and not n.endswith("norm.weight")
                                  or "attn_compressor_" in n and not n.endswith("norm.weight")),
    }
    return {"violations": {k: len(x) for k, x in v.items()}, "invariant_holds": not any(v.values())}


def summarize_ds41f(parsed: dict) -> dict:
    t = parsed["tensors"]
    return {"model": "DeepSeek-V4.1-Flash-1214-GSQ-RCO", "rung": "IQ1_M", "tensor_count": len(t),
            "header": parsed["header"], "type_counts": dict(Counter(t.values())),
            "gate_up_tied": check_gate_up_tied(t), "down_vs_gate_up": down_vs_gate_up(t),
            "final_block": final_block_precision(t), "dense_floor": check_dense_floor(t)}


def summarize_glm() -> dict:
    out = {}
    for rung, s in GLM54.items():
        out[rung] = dict(s, invariant_down_more_high=s["down"][1] > s["gate_up"][1],
                         gate_up_blocks_sum=sum(s["gate_up"]), down_blocks_sum=sum(s["down"]),
                         sums_match_routed_blocks=sum(s["gate_up"]) == sum(s["down"]) == s["routed_blocks"])
    return out


def summarize_q38fn(parsed: dict | None) -> dict:
    meta = {"source": "w2a.md", "experts_retained": 256, "experts_unpruned": 512, "layers": 48,
            "active_per_token": 10, "shard1_gb": 29.6, "shard2_gb": 28.8, "shard2_type": "IQ4_NL",
            "mmproj_bytes": 907543008}
    if parsed is None:
        return {"meta": meta, "allocation_present": False}
    t, e = parsed["tensors"], parsed["experts"]
    g = _layers(t, "ffn_gate_exps.weight")
    kept = {n: sum(1 for v in d.values() if v) for n, d in e.items()}
    return {"meta": meta, "allocation_present": True, "tensor_count": len(t), "header": parsed["header"],
            "type_counts": dict(Counter(t.values())), "moe_layers": len(g),
            "gate_up_tied": check_gate_up_tied(t), "down_vs_gate_up": down_vs_gate_up(t),
            "kept_experts_per_layer_min": min(kept.values()) if kept else None,
            "kept_experts_per_layer_max": max(kept.values()) if kept else None}


# ---- (e) metadata validation ------------------------------------------------
GIB = 1024 ** 3
MI210_BYTES = 64 * GIB
MMPROJ_BYTES = 907_543_008
KV_HEADROOM_BYTES = 4 * GIB


def validate_q38fn_coder_metadata(expert_count, shard1_bytes, shard2_bytes, *, unpruned_experts=512,
                                  gpu_bytes=MI210_BYTES, mmproj_bytes=MMPROJ_BYTES,
                                  kv_headroom_bytes=KV_HEADROOM_BYTES) -> dict:
    """Assert 256 experts (50% of 512) and single-MI210 fit (shard1+mmproj+KV on GPU, shard2 on host)."""
    if expert_count != 256 or expert_count * 2 != unpruned_experts:
        raise ValueError(f"expected 256 of {unpruned_experts} experts (50%), got {expert_count}")
    for n, v in (("shard1_bytes", shard1_bytes), ("shard2_bytes", shard2_bytes)):
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"{n} must be a positive int")
    gpu_need = shard1_bytes + mmproj_bytes + kv_headroom_bytes
    if gpu_need > gpu_bytes:
        raise ValueError(f"does not fit one MI210: need {gpu_need} > {gpu_bytes}")
    return {"ok": True, "expert_fraction": expert_count / unpruned_experts, "gpu_resident_bytes": gpu_need,
            "gpu_headroom_bytes": gpu_bytes - gpu_need, "shard2_placement": "host_ram",
            "shard2_bytes": shard2_bytes}


# ---- (f) role-gated A/B -----------------------------------------------------
ROLES = ("coding", "general", "vision")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def evaluate_q38fn_coder_ab(unpruned_res, coder_res, kld_gate=0.01, retention_gate=0.95) -> dict:
    """Fail-closed per-role verdict. Inputs: {"scores": {role: {suite: v}}, "kld": {role: v}, "aa_floor": v}.
    A role passes only if every suite has retention >= gate and KLD - A/A floor <= kld_gate.
    Missing/non-finite data => FAIL (unmeasured). Coding pass never implies general/vision pass."""
    roles = {}
    for role in ROLES:
        reasons = []
        try:
            us = unpruned_res["scores"][role]
            cs = coder_res["scores"][role]
            kld = coder_res["kld"][role]
            floor = coder_res["aa_floor"]
            if not us or not isinstance(us, dict):
                raise KeyError("no suites")
        except (KeyError, TypeError):
            roles[role] = {"verdict": "FAIL", "measured": False, "reasons": ["unmeasured"]}
            continue
        ret = {}
        for suite, base in us.items():
            c = cs.get(suite) if isinstance(cs, dict) else None
            if not (_finite(base) and base > 0 and _finite(c)):
                reasons.append(f"{suite}: invalid score")
                continue
            ret[suite] = c / base
            if ret[suite] < retention_gate:
                reasons.append(f"{suite}: retention {ret[suite]:.3f} < {retention_gate}")
        if not _finite(kld) or not _finite(floor):
            reasons.append("kld/aa_floor invalid")
            excess = None
        else:
            excess = kld - floor
            if excess > kld_gate:
                reasons.append(f"kld excess {excess:.4f} > {kld_gate}")
        roles[role] = {"verdict": "FAIL" if reasons else "PASS", "measured": True, "retention": ret,
                       "kld_excess": excess, "reasons": reasons}
    passed = [r for r in ROLES if roles[r]["verdict"] == "PASS"]
    return {"roles": roles, "admitted_roles": passed, "kld_gate": kld_gate,
            "coder_only_admissible": passed == ["coding"] or ("coding" in passed and len(passed) < 3),
            "general_purpose_admissible": len(passed) == len(ROLES)}


# ---- table ------------------------------------------------------------------
def build_table(ds41f_path=DS41F_PATH, q38fn_path=Q38FN_PATH) -> dict:
    ds = summarize_ds41f(parse_file(ds41f_path))
    q = summarize_q38fn(parse_file(q38fn_path) if Path(q38fn_path).exists() else None)
    glm = summarize_glm()
    return {
        "schema": SCHEMA_VERSION, "compatible_with": COMPAT_SCHEMA, "consumer": "GGUF-RECIPE-REFTRACES",
        "date": "2026-12-25", "handoff": "QUANT-RCO-PRIOR-AND-Q38FN-CODER-1",
        "sources": {"ds41f": str(ds41f_path), "glm54": "w0m.md", "q38fn_coder": str(q38fn_path)},
        "bpw_table": BPW,
        "models": {"ds41f_iq1_m": ds, "glm54": glm, "q38fn_coder": q},
        "invariants": {
            "a_gate_up_tied": {"ds41f": ds["gate_up_tied"]["invariant_holds"],
                               "q38fn_coder": q.get("gate_up_tied", {}).get("invariant_holds")},
            "b_down_more_high": {"ds41f": ds["down_vs_gate_up"]["invariant_holds"],
                                 "glm54": {k: v["invariant_down_more_high"] for k, v in glm.items()},
                                 "q38fn_coder_mean_bpw": q.get("down_vs_gate_up", {}).get("mean_bpw_invariant_holds"),
                                 "note": "block-count form is DS41F/GLM only; Q38FN-Coder has a 3-type ladder, judged on mean bpw"},
            "c_final_block_highest": {"ds41f": ds["final_block"]["invariant_holds"]},
            "d_dense_floor": {"ds41f": ds["dense_floor"]["invariant_holds"]},
        },
        "dense_floor_rules": {"Q8_0": ["attn_kv", "attn_q_a"],
                              "Q5_K": ["shared_experts", "attn_q_b", "attn_output"],
                              "BF16": ["router(ffn_gate_inp)", "indexer", "compressor"]},
        "q38fn_coder_ab_gate": {"kld_gate_over_aa_floor": 0.01, "retention_gate": 0.95,
                                "roles": list(ROLES), "fail_closed": True},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    table = build_table()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
