"""COLAB-SDPO-STACK-DECONTAM-AND-RETENTION-1: pure-CPU offline prep (0.00 CU).

Uniform rank-16 LoRA spec, assistant-only token budgets, four-stage decontamination,
stage-decomposed A/B/N retention with a HOLD_KEEP_BASE guard. Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

IGNORE_INDEX = -100
UNIFORM_RANK = 16
UNIFORM_ALPHA = 32
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FIXED_SEEDS = (42, 137)
GUARD_SUITES = ("instruction", "tool_calling")
RECEIPT_NAME = "sdpo_stack_decontam_retention.receipt.json"


class SpecError(ValueError):
    """Contract violation (fails closed)."""


# ---------------------------------------------------------------- 1. LoRA spec
def build_lora_spec(num_layers: int, *, rank: int = UNIFORM_RANK, alpha: int = UNIFORM_ALPHA,
                    layer_ranks: dict[int, int] | None = None,
                    nonuniform_justification: str | None = None) -> dict:
    """Uniform r=16/alpha=32 on all linear projections of every layer by default."""
    if num_layers <= 0:
        raise SpecError("num_layers must be positive")
    per_layer = {i: rank for i in range(num_layers)}
    if layer_ranks:
        per_layer.update({int(k): int(v) for k, v in layer_ranks.items()})
    spec = {"r": rank, "lora_alpha": alpha, "target_modules": list(TARGET_MODULES),
            "num_layers": num_layers, "layer_ranks": per_layer,
            "nonuniform_justification": nonuniform_justification}
    validate_lora_spec(spec)
    return spec


def validate_lora_spec(spec: dict) -> None:
    ranks = spec.get("layer_ranks") or {}
    if set(map(int, ranks)) != set(range(spec.get("num_layers", 0))):
        raise SpecError("layer_ranks must cover every transformer layer")
    if set(spec.get("target_modules", ())) != set(TARGET_MODULES):
        raise SpecError("must adapt all linear projections")
    nonuniform = any(v != UNIFORM_RANK for v in ranks.values()) or len(set(ranks.values())) > 1 \
        or spec.get("r") != UNIFORM_RANK
    if nonuniform:
        tag = (spec.get("nonuniform_justification") or "").strip()
        if not tag:
            raise SpecError("non-uniform / non-16 rank requires nonuniform_justification tag")
    elif spec.get("lora_alpha") != UNIFORM_ALPHA:
        raise SpecError(f"lora_alpha must be {UNIFORM_ALPHA} for uniform r=16")


# ------------------------------------------------- token budget (assistant only)
def build_labels(prompt_ids: list[int], response_ids: list[int]) -> list[int]:
    """System/user/prompt tokens -> -100; only assistant response tokens supervised."""
    return [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)


def supervised_token_count(labels: list[int]) -> int:
    return sum(1 for t in labels if t != IGNORE_INDEX)


def token_budget_report(examples: list[dict], budget: int | None = None) -> dict:
    """examples: {prompt_ids, response_ids}. Budget tracks ONLY assistant tokens."""
    sup = total = 0
    for ex in examples:
        labels = build_labels(ex["prompt_ids"], ex["response_ids"])
        sup += supervised_token_count(labels)
        total += len(labels)
    return {"supervised_tokens": sup, "total_tokens": total, "masked_tokens": total - sup,
            "budget": budget, "within_budget": budget is None or sup <= budget}


# ------------------------------------------------------------ 2. decontamination
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def norm_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def ngrams(text: str, k: int, *, chars: bool = False) -> set:
    s = normalize(text)
    if chars:
        s = s.replace(" ", "")
        return {s[i:i + k] for i in range(len(s) - k + 1)}
    w = s.split()
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}


def containment(a: set, b: set) -> float:
    return len(a & b) / len(a) if a else 0.0


def jaccard(a: set, b: set) -> float:
    u = a | b
    return len(a & b) / len(u) if u else 0.0


@dataclass
class DecontamResult:
    retained: list[dict]
    drop_counts: dict[str, int]
    dropped: dict[str, list[int]] = field(default_factory=dict)
    receipt: dict = field(default_factory=dict)


class DecontamPipeline:
    """rows: {id, text, source?}. heldout: {id, text, suite?}."""

    def __init__(self, heldout: list[dict], heldout_suites: set[str] | None = None, *,
                 k: int = 13, chars: bool = False, overlap_threshold: float = 0.5,
                 within_threshold: float = 0.9):
        self.heldout = heldout
        self.suites = {s.lower() for s in (heldout_suites or {h.get("suite") for h in heldout if h.get("suite")})}
        self.k, self.chars, self.thr, self.within_thr = k, chars, overlap_threshold, within_threshold
        self.hashes = {norm_hash(h["text"]) for h in heldout}
        self.grams = [ngrams(h["text"], k, chars=chars) for h in heldout]

    def run(self, rows: list[dict]) -> DecontamResult:
        names = ("source_overlap", "exact_hash", "ngram_overlap", "within_split_dedup")
        counts = dict.fromkeys(names, 0)
        dropped: dict[str, list] = {n: [] for n in names}
        cur = list(rows)

        def drop(stage, keep):
            nonlocal cur
            kept = []
            for r in cur:
                if keep(r):
                    kept.append(r)
                else:
                    counts[stage] += 1
                    dropped[stage].append(r["id"])
            cur = kept

        drop(names[0], lambda r: str(r.get("source", "")).lower() not in self.suites)
        drop(names[1], lambda r: norm_hash(r["text"]) not in self.hashes)
        drop(names[2], lambda r: not self._ngram_hit(r["text"]))
        seen_h: set[str] = set()
        seen_g: list[set] = []

        def fresh(r):
            h = norm_hash(r["text"])
            g = ngrams(r["text"], self.k, chars=self.chars)
            if h in seen_h or (g and any(jaccard(g, s) >= self.within_thr for s in seen_g)):
                return False
            seen_h.add(h)
            seen_g.append(g)
            return True

        drop(names[3], fresh)
        receipt = {"stages": list(names), "drop_counts": counts, "input_rows": len(rows),
                   "retained_rows": len(cur), "retained_ids": [r["id"] for r in cur],
                   "k": self.k, "char_ngrams": self.chars, "overlap_threshold": self.thr,
                   "within_threshold": self.within_thr}
        return DecontamResult(cur, counts, dropped, receipt)

    def _ngram_hit(self, text: str) -> bool:
        g = ngrams(text, self.k, chars=self.chars)
        return bool(g) and any(containment(g, h) >= self.thr or containment(h, g) >= self.thr
                               for h in self.grams if h)


def run_four_stage_decontamination(rows, heldout, **kw) -> DecontamResult:
    suites = kw.pop("heldout_suites", None)
    return DecontamPipeline(heldout, suites, **kw).run(rows)


# ---------------------------------------------------------------- 3. retention
def evaluate_stage_retention(base: dict, stacked: dict, *, seeds=FIXED_SEEDS, target_key: str = "target",
                             guard_floor: float = 0.0, tolerance: float = 0.02,
                             weights: tuple[float, float] = (1.0, 1.0)) -> dict:
    """base/stacked: {seed: {"target": score, "guards": {suite: {"pass": n, "total": m}}}}.

    A = mean target delta; B = mean guard-rate delta (negative = drift); N = wA*A + wB*B.
    HOLD_KEEP_BASE if any guard rate < floor or regresses by more than tolerance on any seed.
    """
    if tuple(seeds) != FIXED_SEEDS:
        raise SpecError(f"seeds must be fixed {FIXED_SEEDS}")
    a_s, b_s, guard_rows, slips = [], [], {}, []
    for s in seeds:
        a_s.append(stacked[s][target_key] - base[s][target_key])
        deltas = []
        for suite in GUARD_SUITES:
            bg, sg = base[s]["guards"][suite], stacked[s]["guards"][suite]
            br, sr = bg["pass"] / bg["total"], sg["pass"] / sg["total"]
            deltas.append(sr - br)
            guard_rows[f"{suite}@{s}"] = {"base_pass": bg["pass"], "stacked_pass": sg["pass"],
                                          "total": sg["total"], "delta_rate": sr - br}
            if sr < guard_floor:
                slips.append(f"{suite}@{s}: rate {sr:.3f} < floor {guard_floor}")
            elif br - sr > tolerance:
                slips.append(f"{suite}@{s}: regression {br - sr:.3f} > tol {tolerance}")
        b_s.append(statistics.fmean(deltas))
    a, b = statistics.fmean(a_s), statistics.fmean(b_s)
    n = weights[0] * a + weights[1] * b
    hold = bool(slips)
    return {"seeds": list(seeds), "A": a, "B": b, "N": n, "A_per_seed": a_s, "B_per_seed": b_s,
            "guards": guard_rows, "slips": slips,
            "stacked_decision": "HOLD_KEEP_BASE" if hold else "PROMOTE_STACK",
            "base_deployable": True}


# ---------------------------------------------------------------- bundle
def build_offline_bundle(out_dir: str | Path, *, spec: dict, examples: list[dict], rows: list[dict],
                         heldout: list[dict], retention: dict | None = None,
                         token_budget: int | None = None, **decontam_kw) -> dict:
    validate_lora_spec(spec)
    dec = run_four_stage_decontamination(rows, heldout, **decontam_kw)
    receipt = {"task": "COLAB-SDPO-STACK-DECONTAM-AND-RETENTION-1", "cu": 0.0, "lora": spec,
               "token_budget": token_budget_report(examples, token_budget),
               "decontam": dec.receipt, "retention": retention}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def validate_offline_bundle(out_dir: str | Path) -> list[str]:
    p = Path(out_dir) / RECEIPT_NAME
    if not p.exists():
        return ["missing receipt"]
    r = json.loads(p.read_text())
    errs = []
    try:
        r["lora"]["layer_ranks"] = {int(k): v for k, v in r["lora"]["layer_ranks"].items()}
        validate_lora_spec(r["lora"])
    except (SpecError, KeyError) as e:
        errs.append(f"lora: {e}")
    d = r.get("decontam", {})
    if d.get("input_rows", -1) - sum(d.get("drop_counts", {}).values()) != d.get("retained_rows"):
        errs.append("decontam counts inconsistent")
    if not r.get("token_budget", {}).get("within_budget", False):
        errs.append("token budget exceeded")
    ret = r.get("retention")
    if ret and not ret.get("base_deployable"):
        errs.append("base not certified deployable")
    return errs
