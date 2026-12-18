#!/usr/bin/env python3
"""Offline Voltron/LFM3 packets: A = graphene-root LFM3 carryover, B = M8.5 ablation.

Plan/gate only: no model is loaded or run. The M8.5 CPU reference is a clean-room
NumPy implementation of the audited math, not a copy of the upstream plugin.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

RECEIPT_ID = "MODEL-VOLTRON-LFM3-GRAPHENE-CARRYOVER-1"
OUT_DIR = Path("data/s2-dec18-intake-20261218")
PLUGIN_PATH = Path("/mnt/raid0/llm/tmp/dive-20261218/d06-audit/voltron-plugin.py")
LLAMA_ARCH = Path("/mnt/raid0/llm/llama.cpp/src/llama-arch.cpp")

QUANTS_GB = {"BF16": 3.99, "Q8_0": 2.12, "Q6_K": 1.64, "Q4_K_M": 1.25, "Q2_K": 0.836}
ARCH = {"layers": 24, "conv": 13, "swa": 5, "full_attn": 6, "d_model": 2048,
        "q_heads": 16, "kv_heads": 4, "vocab": 128000}
HEADLINE_TAG = "BF16+M8.5+long-think"
HEADLINES = {
    "HumanEval": "97.0% (164x1)", "MATH-500": "472/500", "GPQA": "63.6% (198x1)",
    "AIME26": "61.7% (30x4)", "LCB test6": "47.7%", "IFEval": "93.8%",
}
NONINF_LB_PP = -2.0
MIN_SPEEDUP = 0.10
DIGIT_RUN = re.compile(r"\d{12,19}")


# ---------------------------------------------------------------- Packet A gates
def check_score_inheritance(claim):
    """Fail closed if a BF16+M8.5 headline is attributed to a standalone GGUF."""
    errors = []
    if claim.get("config_tag") != HEADLINE_TAG and claim.get("artifact", "").startswith("gguf"):
        errors.append("headline scores are tagged BF16+M8.5+long-think only; do not inherit onto standalone GGUF")
    if claim.get("artifact", "").startswith("gguf") and claim.get("has_standalone_ablation") is not True:
        errors.append("no standalone GGUF ablation exists; inherited score rejected")
    return errors


def phone_peak_ram_gb(weights_gb, kv_gb, hybrid_state_gb, scratch_gb, abi_thermal_gb):
    return round(weights_gb + kv_gb + hybrid_state_gb + scratch_gb + abi_thermal_gb, 6)


def check_phone_fit(claim, budget_gb=None):
    """Reject phone-fit claims that rest on weight size alone."""
    errors = []
    needed = ("weights_gb", "kv_gb", "hybrid_state_gb", "scratch_gb", "abi_thermal_gb")
    missing = [k for k in needed if claim.get(k) is None]
    if missing:
        errors.append("phone fit cannot be claimed from weight size alone; missing: " + ",".join(missing))
        return errors
    if budget_gb is None or claim.get("measured_on_phone") is not True:
        errors.append("phone fit requires measured peak RAM on device and an explicit budget")
        return errors
    if phone_peak_ram_gb(*(claim[k] for k in needed)) > budget_gb:
        errors.append("phone peak RAM exceeds budget")
    return errors


def stage3_advance(lb_pp, speedup, ram_ok, abi_ok, thermal_ok):
    """Paired quality LB > -2 pp, >=10% faster median time-to-valid-answer, phone gates."""
    reasons = []
    if lb_pp is None or not lb_pp > NONINF_LB_PP:
        reasons.append("noninferiority LB must exceed -2.0 pp")
    if speedup is None or speedup < MIN_SPEEDUP:
        reasons.append("median time-to-valid-answer speedup must be >= 10%")
    for ok, name in ((ram_ok, "phone_peak_ram"), (abi_ok, "abi"), (thermal_ok, "thermal")):
        if ok is not True:
            reasons.append(f"{name} gate not met")
    return {"advance": not reasons, "reasons": reasons}


def llama_lfm_gap(path=LLAMA_ARCH):
    names = set()
    if Path(path).exists():
        names = set(re.findall(r'"(lfm\w*)"', Path(path).read_text()))
    return {"archs_found": sorted(names), "has_lfm2": "lfm2" in names, "has_lfm2moe": "lfm2moe" in names,
            "has_lfm3": "lfm3" in names, "requires": ">= b12128 or 2-5 eng-day forward-port"}


def build_packet_a():
    return {
        "packet": "A_graphene_root_lfm3_upgrade_carryover", "priority": "PRIMARY",
        "candidates": [
            {"id": "incumbent", "desc": "actual graphene-root phone incumbent"},
            {"id": "lfm3_1p7b_official", "desc": "official LFM3-1.7B"},
            *[{"id": f"voltron_1p4_mini_{q.lower()}", "desc": "Voltron-1.4-mini standalone GGUF", "file_gb": gb}
              for q, gb in QUANTS_GB.items()],
        ],
        "architecture": ARCH,
        "freeze": ["tokenizers", "chat_templates", "equal_output_budget", "equal_wall_budget",
                   "untouched_later_private_tasks"],
        "budget_flags": {"spec_ctx": "262k", "eval_ctx": "32k", "eval_max_output": "24k",
                         "quickstart_default_output": 8192,
                         "note": "262k is a card spec; accuracy only evaluated at 32k; set output budget explicitly"},
        "phone_peak_ram_components": ["weights", "hybrid_conv_swa_fullattn_state", "kv_cache",
                                      "runtime_scratch", "abi_thermal_throttling_budget"],
        "gates": {
            "no_inherit_bf16_m85_scores_to_standalone_gguf": True,
            "no_phone_fit_from_1p25_gb_q4_k_m_weights": True,
            "phone_fit_claimed": False, "scores_inherited": False,
        },
        "llama_cpp_gap": llama_lfm_gap(),
        "stage3_rule": {"noninferiority_lb_pp_gt": NONINF_LB_PP, "median_ttva_speedup_ge": MIN_SPEEDUP,
                        "require": ["phone_peak_ram", "abi", "thermal"]},
        "status": "offline_plan_only", "inference_executed": False,
    }


# ---------------------------------------------------------------- Packet B audits
def audit_plugin_memmap(path=PLUGIN_PATH):
    p = Path(path)
    if not p.exists():
        return {"present": False, "copies_to_device": False, "zero_vram_claim_refuted": False, "lines": []}
    lines = p.read_text().splitlines()
    hits = [i + 1 for i, ln in enumerate(lines) if "np.array(np.memmap(" in ln]
    dev = [i + 1 for i, ln in enumerate(lines) if ".to(self.device)" in ln]
    window = [h for h in hits if 225 <= h <= 260]
    ok = bool(window) and any(h <= d <= h + 3 for h in window for d in dev)
    return {"present": True, "copies_to_device": ok, "zero_vram_claim_refuted": ok,
            "memmap_copy_lines_225_260": window, "n_memmap_copies": len(hits)}


def license_audit():
    return {"license": "LFM Open License v1.0", "revenue_threshold_usd": "10M annual",
            "standalone_license_file": False, "fail_closed": True,
            "note": "resolve model, runtime/table, teacher-output licensing before redistribution"}


def decontamination_audit():
    return {"ngram13_sufficient": False, "teacher_trace_decontamination_verified": False, "fail_closed": True}


def build_packet_b():
    return {
        "packet": "B_m85_optional_ablation", "priority": "SEPARATE_OPTIONAL", "full_m85_table_gb": 2.43,
        "score_ledger": [{"bench": k, "value": v, "config_tag": HEADLINE_TAG, "inherit_to_gguf": False}
                         for k, v in HEADLINES.items()],
        "license": license_audit(), "decontamination": decontamination_audit(),
        "memory_accounting": {"plugin_audit": audit_plugin_memmap(), "cold_warm": "measure separately; host copy + device copy"},
        "rollback_slot_reuse_checklist": ["accept/reject equality vs M8.5 target distribution",
                                          "draft rollback resets zone/h_cnt/last_pos", "slot reuse clears state",
                                          "batch reorder invariance"],
        "port_estimate_eng_days": "3-7 (ROCm gfx90a, logits hook) only after CPU reference parity",
        "cpu_reference": "m85_cpu_reference in scripts/analysis/voltron_lfm3_packet.py",
        "status": "offline_plan_only",
    }


# ---------------------------------------------------------------- M8.5 CPU reference
TOKEN_ORDERS = (2, 3, 4, 6)
STRUCT_ORDERS = (3, 5)
VIEW_ORDERS = tuple(("tok", o) for o in TOKEN_ORDERS) + tuple(("str", o) for o in STRUCT_ORDERS)
_MASK = (1 << 64) - 1
_PRIME = 0x100000001B3
_BASIS = 0xCBF29CE484222325


def ngram_hash(ids, view, table_size):
    """Deterministic FNV-1a style hash of the last `order` ids for a view index."""
    kind, order = VIEW_ORDERS[view]
    h = (_BASIS ^ (view * 0x9E3779B1)) & _MASK
    tail = list(ids)[-order:]
    for t in tail:
        v = int(t) if kind == "tok" else int(t) & 0xFF  # structural: coarse class bits
        h = ((h ^ v) * _PRIME) & _MASK
    h ^= len(tail) << 56
    return int(h % table_size)


def hash_views(ids, table_size):
    return [ngram_hash(ids, v, table_size) for v in range(len(VIEW_ORDERS))]


def dequant(val_q, scale):
    return val_q.astype(np.float32) * np.float32(np.float16(scale))


def rank8_project(latent, u, v):
    """Rank-8 low-rank projection: (latent @ u[d,8]) @ v[8,d_out]."""
    assert u.shape[1] == 8 and v.shape[0] == 8
    return (latent.astype(np.float32) @ u.astype(np.float32)) @ v.astype(np.float32)


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def kl_div(p_guided, p_base, eps=1e-12):
    p = np.asarray(p_guided, dtype=np.float64)
    q = np.asarray(p_base, dtype=np.float64)
    return float(max(0.0, np.sum(p * (np.log(p + eps) - np.log(q + eps)))))


class ZoneRouter:
    """Per-slot zone state with fail-closed reset on rollback / slot reuse."""

    def __init__(self, n_slots, threshold=0.5):
        self.threshold = threshold
        self.zone = np.full(n_slots, -1, dtype=np.int8)
        self.h_cnt = np.zeros(n_slots, dtype=np.int32)
        self.last_pos = np.full(n_slots, -1, dtype=np.int32)

    def gate(self, slot, scores, pos):
        scores = np.asarray(scores, dtype=np.float64)
        z = int(scores.argmax())
        on = float(scores.max()) >= self.threshold
        self.zone[slot] = z if on else -1
        self.h_cnt[slot] += 1
        self.last_pos[slot] = pos
        return (z if on else -1)

    def snapshot(self, slot):
        return (int(self.zone[slot]), int(self.h_cnt[slot]), int(self.last_pos[slot]))

    def rollback(self, slot, snap=None):
        """Restore snapshot; if none, reset to initial state (fail closed)."""
        z, c, p = snap if snap is not None else (-1, 0, -1)
        self.zone[slot], self.h_cnt[slot], self.last_pos[slot] = z, c, p

    def reset_slot(self, slot):
        self.rollback(slot, None)


def m85_cpu_reference(base_logits, bias, gate, kl_cap=0.195):
    """Guided logits = base + gate*bias; returns probs, KL(guided||base), bounded flag.

    Bounded-KL gate: if KL exceeds kl_cap, bisect gate down to satisfy cap.
    """
    base = np.asarray(base_logits, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    p_base = softmax(base)
    g = float(gate)
    kl = kl_div(softmax(base + g * bias), p_base)
    clamped = False
    if kl > kl_cap:
        clamped = True
        lo, hi = 0.0, g
        for _ in range(40):
            mid = (lo + hi) / 2
            if kl_div(softmax(base + mid * bias), p_base) > kl_cap:
                hi = mid
            else:
                lo = mid
        g = lo
        kl = kl_div(softmax(base + g * bias), p_base)
    return {"probs": softmax(base + g * bias), "kl": kl, "gate_used": g, "clamped": clamped,
            "within_cap": kl <= kl_cap + 1e-9}


# ---------------------------------------------------------------- rendering
def round_floats(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: round_floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [round_floats(v) for v in o]
    return o


def build_receipt():
    return round_floats({"receipt_id": RECEIPT_ID, "status": "offline_plan_only",
                         "packet_a": build_packet_a(), "packet_b": build_packet_b()})


def validate_receipt(r):
    errs = []
    if not isinstance(r, dict) or "packet_a" not in r or "packet_b" not in r:
        return ["receipt needs separate packet_a and packet_b"]
    g = r["packet_a"].get("gates", {})
    if g.get("phone_fit_claimed") is not False or g.get("scores_inherited") is not False:
        errs.append("phone fit / score inheritance must be false")
    if r["packet_b"].get("packet") == r["packet_a"].get("packet"):
        errs.append("packets must be distinct")
    if DIGIT_RUN.search(json.dumps(r)):
        errs.append("12-19 digit run present")
    return errs


def render_md_a(a):
    rows = "\n".join(f"- {c['id']}: {c['desc']}" + (f" ({c['file_gb']} GB)" if "file_gb" in c else "") for c in a["candidates"])
    gap = a["llama_cpp_gap"]
    return f"""# MODEL-VOLTRON-LFM3-GRAPHENE-PACKET (Packet A, PRIMARY)

graphene-root LFM3-1.7B upgrade carryover. Offline plan only; nothing was loaded or run.

## Candidates
{rows}

## Architecture
24L: 13 conv, 5 SWA, 6 full-attn; d=2048; 16Q/4KV; 128k vocab.

## Frozen protocol
Frozen tokenizers/templates, equal output and wall budgets, untouched later private tasks.
Flags: 262k spec vs 32k eval ctx; 24k max output eval vs 8192 quick-start default.

## Gates
- DO NOT inherit BF16+M8.5 headline scores onto standalone GGUF.
- DO NOT claim phone fit from 1.25 GB Q4_K_M weight size. Phone peak RAM = weights + hybrid conv/SWA/full-attn state + KV cache + runtime scratch + ABI/thermal throttling budget.

## llama.cpp gap
Local archs: {', '.join(gap['archs_found'])}; lfm3 present: {gap['has_lfm3']}. Needs {gap['requires']}.

## Stage-3 advance rule
Paired quality diff 95% LB > -2.0 pp, median time-to-valid-answer >= 10% faster at equal output and wall budgets, and phone peak RAM/ABI/thermal met.
"""


def render_md_b(b):
    led = "\n".join(f"- {s['bench']}: {s['value']} [{s['config_tag']} only]" for s in b["score_ledger"])
    pa = b["memory_accounting"]["plugin_audit"]
    return f"""# VOLTRON-M85-ABLATION-PACKET (Packet B, SEPARATE OPTIONAL)

Full M8.5 table (2.43 GB) ablation; separate from Packet A.

## Score provenance ledger (fail-closed if inherited to standalone GGUF)
{led}

## License and decontamination
- LFM Open License v1.0 ($10M annual-revenue threshold); no standalone LICENSE file in Voltron listing.
- 13-gram check is insufficient for teacher/trace decontamination.

## Memory accounting
voltron-plugin.py copies `np.array(np.memmap(...))` to `self.device` (lines {pa.get('memmap_copy_lines_225_260')}); this refutes the zero-VRAM claim.

## Rollback / slot-reuse checklist
""" + "\n".join(f"- {c}" for c in b["rollback_slot_reuse_checklist"]) + f"""

## Port budget
{b['port_estimate_eng_days']}. CPU reference: `m85_cpu_reference` (6 views, INT8+FP16 dequant, rank-8, zone router, bounded KL).
"""


def write_all(out=OUT_DIR):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    r = build_receipt()
    errs = validate_receipt(r)
    if errs:
        raise SystemExit("; ".join(errs))
    (out / f"{RECEIPT_ID}.json").write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    (out / "MODEL-VOLTRON-LFM3-GRAPHENE-PACKET.md").write_text(render_md_a(r["packet_a"]))
    (out / "VOLTRON-M85-ABLATION-PACKET.md").write_text(render_md_b(r["packet_b"]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    write_all(ap.parse_args().out)


if __name__ == "__main__":
    main()
