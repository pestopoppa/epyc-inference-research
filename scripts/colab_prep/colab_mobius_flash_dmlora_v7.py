"""Train, calibrate and Pareto-simulate the MOBIUS-1-Flash DM-LoRA v7 routing adapter.

Modes: ``--mode dry-run`` (tiny CPU stand-in exercising every stage in seconds) and
``--mode real`` (full A100 run against vllm-sr/mobius-1-flash on dataset_v7).

Real data includes decision rows, paired validation outcomes joined by task ID,
and a summary with training-derived token medians. Missing labels mask individual heads.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

if TYPE_CHECKING:
    import numpy as np

MODEL_ID = "vllm-sr/mobius-1-flash"
REVISION = "975affaee21d6f93d6e87b07006d71fb7def7691"
CODE_TOKEN_IDS_SHA256 = "b190378a8a2bb2db73cd413811e306b170e8e6a2ae6f006f6940e1bdf905d8ca"
CORE_FINGERPRINT = "f936aef8e85ebad5cba08f4906e9fd26ee3ceeb3fb8b10bd7b53c31756aa1042"
ADAPTER = "dm_lora_v7"
RECEIPT = "COLAB-MOBIUS-FLASH-DMLORA-V7-1"
RANK, ALPHA, PROJECTION_COUNT, TENSOR_COUNT = 16, 32, 248, 496
TARGETS = (
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
)
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
FULL_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
DELTA_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
# Axis lengths required by the converter's grouped-head reordering.
TILED_AXES = {"in_proj_qkv": ("lora_b", 0, 8192), "in_proj_z": ("lora_b", 0, 4096),
              "in_proj_a": ("lora_b", 0, 32), "in_proj_b": ("lora_b", 0, 32),
              "out_proj": ("lora_a", 1, 4096)}
SPLIT_FILES = {
    "train": "train.jsonl", "calib": "calib.jsonl", "val": "val.jsonl",
    "hardneg_val": "hardneg_val.jsonl", "val_paired_4way": "val_paired_4way.jsonl",
}
OPTIONAL_SPLITS = ("hardneg_val",)
MAX_LENGTH = 2048
TEMP_BOUNDS = (0.25, 4.0)

ROLES = ("worker_fast", "frontdoor", "coder_escalation", "architect_general")
MODEL_NAMES = {
    "worker_fast": "LFM2.5-1.2B", "frontdoor": "Qwen4-35B-A3B",
    "coder_escalation": "orcarouter-27B", "architect_general": "DS41F-1214",
}
COST_BUCKETS = ("short", "med", "long", "xlong")
DEFAULT_BUCKET_MEDIANS = {"short": 64.0, "med": 300.0, "long": 900.0, "xlong": 2500.0}
LAMBDAS = (0.0, 1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.35, 0.6, 1.0)
HW_CONSERVATIVE = {  # live v15.1@1c709ef77b, 27B raw 95 t/s
    "worker_fast": {"decode_tps": 358.0, "prefill_tps": 4000.0, "overhead_s": 0.15},
    "frontdoor": {"decode_tps": 190.0, "prefill_tps": 3200.0, "overhead_s": 0.35},
    "coder_escalation": {"decode_tps": 95.0, "prefill_tps": 1008.0, "overhead_s": 0.50},
    "architect_general": {"decode_tps": 33.0, "prefill_tps": 350.0, "overhead_s": 1.00},
}
HW_STOPHARM = {  # 27B StopHarm alpha=0.05, effective 145 t/s
    **HW_CONSERVATIVE,
    "coder_escalation": {**HW_CONSERVATIVE["coder_escalation"], "decode_tps": 145.0},
}
HARDWARE = {"conservative_95tps": HW_CONSERVATIVE, "stopharm_145tps": HW_STOPHARM}

# Training-only loss weights on unsafe false-accept gold labels; keys "edge.head:label". Val/calib unweighted.
DEFAULT_SAFETY_WEIGHTS = {
    "post_frontdoor.post_frontdoor:escalate": 1.5,
    "post_specialist.post_specialist:reinvestigate": 1.5,
    "pre_routing_cap_cost.cap_worker_fast:no": 1.35,
}
# Oracle information must never reach the post_specialist state.
FORBIDDEN_FEATURES = frozenset({"oracle", "oracle_role", "best_role", "gold", "gold_role", "label", "labels", "passing_roles"})
REQUIRED_FEATURES = {
    "pre_routing_cap_cost": ("prompt",), "post_frontdoor": ("prompt", "answer"),
    "post_specialist": ("prompt", "executing_role", "answer"),
}


def choice(instructions, **criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def _yes_no(text):
    return choice(text, yes="Yes.", no="No.")


def _cap(role):
    return _yes_no(
        f"Given the user request and its size/tier metadata, would {MODEL_NAMES[role]} ({role}) "
        f"produce a passing answer on its own? P(pass | x, {MODEL_NAMES[role]})."
    )


def _cost(role):
    return choice(
        f"How many output tokens would {MODEL_NAMES[role]} ({role}) generate to answer this request?",
        short="<=128 tokens", med="129-512 tokens", long="513-1536 tokens", xlong=">1536 tokens",
    )


def _rescue(role):
    return _yes_no(
        f"Would escalating to {MODEL_NAMES[role]} ({role}) rescue (fix) the current answer?"
    )


_VERDICT = _yes_no("Given the request and the candidate answer, is the candidate answer correct?")
QUESTIONS = {
    "pre_routing_cap_cost": {
        **{f"cap_{role}": _cap(role) for role in ROLES},
        **{f"cost_{role}": _cost(role) for role in ROLES},
        "fast_worker_gate": _yes_no("Should this request be routed to worker_fast?"),
        "route_tier": choice(
            "Which reasoning tier best fits the request's actual work?",
            simple_worker="Routine lookup, QA, formatting or single-step operations.",
            hard_code_math="Non-trivial coding, debugging or algorithmic work.",
            architect_consult="Deep derivations, competition math, graduate science or architecture.",
            uncertain="Genuinely ambiguous between tiers; escalate for a second opinion.",
        ),
    },
    "post_frontdoor": {
        "verdict_correct": _VERDICT,
        "post_frontdoor": choice(
            "Given the request and the frontdoor (Qwen4-35B-A3B) answer, accept it or escalate?",
            accept="Answer is correct and complete; return it.",
            escalate="Answer is likely wrong or incomplete; escalate to a stronger model.",
        ),
        "rescue_coder_escalation": _rescue("coder_escalation"),
        "rescue_architect_general": _rescue("architect_general"),
    },
    "post_specialist": {
        "verdict_correct": _VERDICT,
        "post_specialist": choice(
            "Given the request, the executing specialist role and its answer, accept or reinvestigate?",
            accept="Specialist answer is correct; finalize.",
            reinvestigate="Specialist answer has errors or gaps; reinvestigate.",
        ),
        "rescue_architect_general": _rescue("architect_general"),
    },
}
HEADS = tuple(f"{edge}.{name}" for edge, qs in QUESTIONS.items() for name in qs)
LEGACY_ALIASES = {
    "pre_routing_cap_cost.fast_worker_gate": "fast_worker_gate",
    "pre_routing_cap_cost.route_tier": "route_tier",
    "post_frontdoor.post_frontdoor": "post_frontdoor",
    "post_specialist.post_specialist": "post_specialist",
}


def head_options(head):
    edge, name = head.split(".", 1)
    return tuple(QUESTIONS[edge][name]["criteria"])


def is_binary(head):
    return len(head_options(head)) == 2


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


# ------------------------------------------------------------------ rows / data
def decision_features(row):
    features = dict(row["features"])
    for source, target in (
        ("request", "prompt"), ("frontdoor_answer", "answer"),
        ("specialist_answer", "answer"), ("candidate_answer", "answer"),
        ("specialist", "executing_role"),
    ):
        if source in features:
            value = features.pop(source)
            if target in features and features[target] != value:
                raise ValueError(f"conflicting features {source} and {target}")
            features[target] = value
    return features


def row_prompt(row):
    """State, questions, heads and label indices for the observed heads."""
    edge = row["edge"]
    questions = QUESTIONS[edge]
    observed = dict(row["labels"])
    if edge == "post_specialist" and "decision" in observed:
        decision = observed.pop("decision")
        observed[edge] = "accept" if decision == "finalize" else decision
    if unknown := observed.keys() - questions.keys():
        raise ValueError(f"{edge}: unknown label heads {sorted(unknown)}")
    present = [n for n in questions if observed.get(n) is not None]
    labels = []
    for name in present:
        value = observed[name]
        options = tuple(questions[name]["criteria"])
        if value not in options:
            raise ValueError(f"{edge}.{name}: label {value!r} not in {options}")
        labels.append(options.index(value))
    features = decision_features(row)
    missing = [k for k in REQUIRED_FEATURES[edge] if features.get(k) is None]
    leak = FORBIDDEN_FEATURES & features.keys()
    if missing or leak:
        raise ValueError(f"{edge}: bad features (missing={missing}, oracle leak={sorted(leak)})")
    state = compact_json({k: v for k, v in features.items() if v is not None})
    return (
        state, [questions[n] for n in present], tuple(f"{edge}.{n}" for n in present), tuple(labels),
    )


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def row_id(row):
    return row.get("metadata", {}).get("question_id") or row.get("question_id") or row.get("task_id")


def verify_no_leakage(splits):
    ids = {}
    for split, rows in splits.items():
        ids[split] = set()
        for row in rows:
            qid = row_id(row)
            if not isinstance(qid, str) or not qid.strip():
                raise ValueError(f"{split} has an invalid question_id/task_id")
            ids[split].add(qid)
            group = row.get("metadata", {}).get("group_key") or row.get("group_key")
            if isinstance(group, str) and group.strip():
                ids[split].add(group)
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} in ({"val", "hardneg_val"}, {"val", "val_paired_4way"}, {"calib", "calib_paired_4way"}):
                continue
            overlap = ids[a] & ids[b]
            if overlap:
                raise ValueError(f"{a}/{b} identifier overlap: {sorted(overlap)[:5]}")


def verify_paired_row(row):
    for key in ("tier", "prompt_chars", "features", "models"):
        if key not in row:
            raise ValueError(f"val_paired_4way row missing {key}")
    if not math.isfinite(row["prompt_chars"]) or row["prompt_chars"] < 0:
        raise ValueError(f"{row_id(row)}: invalid prompt_chars")
    for role in ROLES:
        m = row["models"].get(role)
        if not m or not {"pass", "tokens_generated", "latency_ms"} <= m.keys():
            raise ValueError(f"{row_id(row)}: models.{role} incomplete")
        if m["pass"] not in (0, 1) or any(
            not isinstance(m[k], int | float) or not math.isfinite(m[k]) or m[k] < 0
            for k in ("tokens_generated", "latency_ms")
        ):
            raise ValueError(f"{row_id(row)}: models.{role} has invalid outcomes")


def join_paired_rows(rows, decision_rows):
    features_by_id = {
        row_id(r): decision_features(r) for r in decision_rows if r["edge"] == "pre_routing_cap_cost"
    }
    joined, seen = [], set()
    for row in rows:
        qid = row_id(row)
        if qid in seen:
            raise ValueError(f"duplicate paired row {qid}")
        seen.add(qid)
        if "outcomes" in row:
            if qid not in features_by_id:
                raise ValueError(f"{qid}: paired row has no matching pre-routing decision")
            models = {
                role: {**metrics, "tokens_generated": metrics.get("tokens")}
                for role, metrics in row["outcomes"].items()
            }
            row = {**row, "features": features_by_id[qid], "models": models}
        verify_paired_row(row)
        joined.append(row)
    return joined


def load_splits(directory):
    directory = Path(directory)
    manifest = {}
    if (directory / "SHA256SUMS").exists():
        for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, filename = line.split()
                manifest[filename] = digest
    splits, digests = {}, {}

    def checked_file(filename):
        path = directory / filename
        digest = sha256_file(path)
        if manifest and manifest.get(filename) != digest:
            raise ValueError(f"SHA256 mismatch for {filename}")
        digests[filename] = digest
        return path

    for split, filename in SPLIT_FILES.items():
        if split in OPTIONAL_SPLITS and not (directory / filename).exists():
            continue
        splits[split] = load_jsonl(checked_file(filename))
    splits["val_paired_4way"] = join_paired_rows(splits["val_paired_4way"], splits["val"])
    # The paired calibration table is checked for leakage and kept out of calibration fitting.
    leakage_splits = dict(splits)
    if (directory / "calib_paired_4way.jsonl").exists():
        leakage_splits["calib_paired_4way"] = load_jsonl(checked_file("calib_paired_4way.jsonl"))
    verify_no_leakage(leakage_splits)
    for split, rows in splits.items():
        if split == "val_paired_4way":
            continue
        for row in rows:
            if not row_prompt(row)[3]:
                raise ValueError(f"{split}/{row_id(row)} has no observed labels")
            weight = float(row.get("metadata", {}).get("sample_weight", 1.0))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"invalid sample weight in {split}")
    summary = {}
    if (directory / "summary.json").exists():
        summary = json.loads(checked_file("summary.json").read_text(encoding="utf-8"))
        if summary.get("t4_holdout_overlap", 0) != 0:
            raise ValueError("dataset summary reports T4:holdout overlap")
    return splits, digests, summary


# ------------------------------------------------------------------ encoding
@dataclass(frozen=True)
class Encoded:
    state: tuple
    questions: tuple
    heads: tuple
    labels: tuple = ()
    weight: float = 1.0
    pair_id: str | None = None
    label_weights: tuple = ()


def encode_prompt(prompt, state_text, questions, heads, labels=(), weight=1.0, pair_id=None,
                  label_weights=()):
    if not questions:
        return Encoded((), (), (), (), weight, pair_id, ())
    question_tokens = prompt.questions(questions)
    state = prompt.state(state_text, listed=questions)
    longest = max(map(len, question_tokens))
    if len(state.ids) + len(state.lead) + longest > MAX_LENGTH:
        features = json.loads(state_text)
        texts = {k: features[k] for k in ("prompt", "answer") if k in features}
        # Shorten the payload and reformat so the listing and JSON structure stay intact.
        for percent in (75, 50, 25, 0):
            for key, text in texts.items():
                retained = len(text) * percent // 100
                if retained < len(text):
                    tail = retained // 3
                    features[key] = text[:retained - tail] + "\n...[truncated]...\n" + text[len(text) - tail:]
            state = prompt.state(compact_json(features), listed=questions)
            if len(state.ids) + len(state.lead) + longest <= MAX_LENGTH:
                break
        else:
            raise ValueError("state and question exceed the token budget")
    blocks = tuple(tuple(state.lead + block) for block in question_tokens)
    sizes = tuple(len(question["criteria"]) for question in questions)
    return Encoded(tuple(state.ids), tuple(zip(blocks, sizes)), heads, labels, weight, pair_id,
                   tuple(label_weights))


def encode_row(prompt, row, weighted=False, safety_weights=None):
    state, questions, heads, labels = row_prompt(row)
    table = DEFAULT_SAFETY_WEIGHTS if safety_weights is None else safety_weights
    label_weights = tuple(
        table.get(f"{head}:{tuple(q['criteria'])[label]}", 1.0)
        for head, q, label in zip(heads, questions, labels, strict=True)
    ) if weighted else ()
    meta = row.get("metadata", {})
    return encode_prompt(prompt, state, questions, heads, labels,
                         weight=float(meta.get("sample_weight", 1.0)), pair_id=meta.get("pair_id"),
                         label_weights=label_weights)


def encode_paired(prompt, row):
    """Label-free inference encoding of all pre_routing_cap_cost questions for a paired row."""
    questions = QUESTIONS["pre_routing_cap_cost"]
    state = compact_json({k: v for k, v in row["features"].items() if v is not None})
    heads = tuple(f"pre_routing_cap_cost.{n}" for n in questions)
    return encode_prompt(prompt, state, list(questions.values()), heads)


# ------------------------------------------------------------------ calibration / metrics
def softmax(logits, temperature=1.0):
    import numpy as np

    scaled = np.asarray(logits, dtype=np.float64) / temperature
    if not np.isfinite(scaled).all():
        raise ValueError("nonfinite logits")
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits, labels, temperature=1.0):
    import numpy as np

    p = softmax(logits, temperature)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None)).mean())


def fit_temperature(logits, labels):
    """Scalar T in [0.25, 4] minimising NLL of softmax(logits / T)."""
    import numpy as np

    logits, labels = np.asarray(logits), np.asarray(labels)
    if len(labels) < 2:
        return 1.0
    objective = partial(nll, logits, labels)
    grid = np.linspace(TEMP_BOUNDS[0], TEMP_BOUNDS[1], 161)
    index = min(range(len(grid)), key=lambda i: objective(grid[i]))
    left, right = grid[max(0, index - 1)], grid[min(index + 1, len(grid) - 1)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        low, high = right - ratio * (right - left), left + ratio * (right - left)
        if objective(low) <= objective(high):
            right = high
        else:
            left = low
    return float(min((grid[index], (left + right) / 2), key=objective))


def _sigmoid(z):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def fit_platt(logits, labels):
    """Binary Platt scaling P(first option) = sigmoid(a * (l0 - l1) + b); Newton on smoothed targets."""
    import numpy as np

    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    positive = labels == 0
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos < 2 or n_neg < 2:
        return 1.0, 0.0
    z = logits[:, 0] - logits[:, 1]
    target = np.where(positive, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    theta = np.array([1.0, 0.0])
    design = np.stack([z, np.ones_like(z)], axis=1)

    def loss(t):
        p = np.clip(_sigmoid(design @ t), 1e-12, 1 - 1e-12)
        return float(-(target * np.log(p) + (1 - target) * np.log(1 - p)).sum())

    for _ in range(100):
        p = _sigmoid(design @ theta)
        grad = design.T @ (p - target)
        hess = design.T @ (design * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while scale > 1e-6 and loss(theta - scale * step) > loss(theta) + 1e-12:
            scale /= 2
        theta = theta - scale * step
        if np.abs(scale * step).max() < 1e-10:
            break
    return float(theta[0]), float(theta[1])


def platt_probs(logits, a, b):
    import numpy as np

    logits = np.asarray(logits, dtype=np.float64)
    p0 = _sigmoid(a * (logits[:, 0] - logits[:, 1]) + b)
    return np.stack([p0, 1 - p0], axis=1)


def binary_auroc(scores, positive):
    import numpy as np

    negatives = np.sort(scores[~positive])
    positives = scores[positive]
    if not len(negatives) or not len(positives):
        return None
    less = np.searchsorted(negatives, positives, side="left")
    through = np.searchsorted(negatives, positives, side="right")
    return float(((less + through) / 2).mean() / len(negatives))


def metrics_from_probs(probs, labels):
    """accuracy, AUROC, NLL, Brier (sum over classes), ECE-15 (max-confidence bins)."""
    import numpy as np

    probs, labels = np.asarray(probs, dtype=np.float64), np.asarray(labels)
    n, k = probs.shape
    pred = probs.argmax(axis=1)
    conf = probs[np.arange(n), pred]
    correct = pred == labels
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = np.abs(np.bincount(bins, weights=conf - correct, minlength=15)).sum() / n
    aucs = [binary_auroc(probs[:, c], labels == c) for c in range(k)] if k > 2 else [
        binary_auroc(probs[:, 0], labels == 0)]
    aucs = [a for a in aucs if a is not None]
    return {
        "count": int(n), "accuracy": float(correct.mean()),
        "auroc": float(np.mean(aucs)) if aucs else None,
        "nll": float(-np.log(np.clip(probs[np.arange(n), labels], 1e-12, None)).mean()),
        "brier": float(np.square(probs - np.eye(k)[labels]).sum(axis=1).mean()),
        "ece15": float(ece),
    }


@dataclass(frozen=True)
class Prediction:
    logits: np.ndarray
    label: int
    pair_id: str | None = None


def prediction_arrays(rows):
    import numpy as np

    return np.stack([r.logits for r in rows]).astype(np.float64), np.array([r.label for r in rows])


def fit_calibration(calib_predictions):
    """Fit T (all heads) and Platt (binary heads) strictly on calib predictions."""
    temperatures, platt = {}, {}
    for head, rows in calib_predictions.items():
        logits, labels = prediction_arrays(rows)
        temperatures[head] = fit_temperature(logits, labels)
        if is_binary(head):
            a, b = fit_platt(logits, labels)
            platt[head] = {"a": a, "b": b, "n": len(labels)}
    return temperatures, platt


def evaluate_variants(val_predictions, temperatures, platt):
    """Per-head raw / temperature / Platt metrics on val."""
    report = {}
    for head, rows in val_predictions.items():
        logits, labels = prediction_arrays(rows)
        entry = {"raw": metrics_from_probs(softmax(logits), labels),
                 "temperature": metrics_from_probs(softmax(logits, temperatures.get(head, 1.0)), labels)}
        if head in platt:
            entry["platt"] = metrics_from_probs(platt_probs(logits, platt[head]["a"], platt[head]["b"]), labels)
        report[head] = entry
    return report


def macro(report, variant):
    import numpy as np

    out = {}
    for key in ("accuracy", "auroc", "nll", "brier", "ece15"):
        values = [e[variant][key] for e in report.values() if variant in e and e[variant][key] is not None]
        out[key] = float(np.mean(values)) if values else None
    return out


def hardneg_report(base_preds, adapted_preds, temperatures):
    """post_specialist regression check on hardneg_val (unsafe = gold reinvestigate/no predicted as accept/yes)."""
    report = {}
    for head in sorted(set(base_preds) | set(adapted_preds)):
        if not head.startswith("post_specialist."):
            continue
        entry = {}
        for tag, preds, temp in (("base", base_preds, 1.0), ("adapted_raw", adapted_preds, 1.0),
                                 ("adapted_temp", adapted_preds, temperatures.get(head, 1.0))):
            if head not in preds:
                continue
            logits, labels = prediction_arrays(preds[head])
            m = metrics_from_probs(softmax(logits, temp), labels)
            m["unsafe_acceptances"] = int(((labels == 1) & (logits.argmax(axis=1) == 0)).sum())
            entry[tag] = m
        if "base" in entry and "adapted_temp" in entry:
            entry["no_regression"] = bool(
                entry["adapted_temp"]["unsafe_acceptances"] <= entry["base"]["unsafe_acceptances"]
                and entry["adapted_temp"]["accuracy"] >= entry["base"]["accuracy"] - 1e-9)
        report[head] = entry
    return report


# ------------------------------------------------------------------ cost medians & Pareto simulator
def bucket_for_tokens(tokens):
    return "short" if tokens <= 128 else "med" if tokens <= 512 else "long" if tokens <= 1536 else "xlong"


def compute_cost_bucket_medians(calib_rows):
    """Median generated tokens per (role, bucket) from calib metadata.tokens_generated; default midpoints otherwise."""
    samples = {role: {b: [] for b in COST_BUCKETS} for role in ROLES}
    for row in calib_rows:
        meta = row.get("metadata") or {}
        tokens = meta.get("cost_tokens") or meta.get("tokens_generated") or {}
        for role in ROLES:
            bucket, n = (row.get("labels") or {}).get(f"cost_{role}"), tokens.get(role)
            if bucket in COST_BUCKETS and isinstance(n, int | float):
                samples[role][bucket].append(float(n))
    return {
        role: {b: float(statistics.median(v)) if v else DEFAULT_BUCKET_MEDIANS[b]
               for b, v in buckets.items()}
        for role, buckets in samples.items()
    }


def dataset_cost_medians(summary, calib_rows):
    medians = compute_cost_bucket_medians(calib_rows)
    stored = summary.get("cost_bucket_medians", {})
    for role, buckets in medians.items():
        for bucket in buckets:
            value = stored.get(role, {}).get(bucket)
            if value is not None:
                if not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid summary cost median for {role}/{bucket}")
                buckets[bucket] = float(value)
    return medians


def predicted_latency(hw, role, prompt_chars, n_out):
    """E[T] = overhead_s + (prompt_chars / 4) / prefill_tps + E[N_out] / decode_tps."""
    c = hw[role]
    return c["overhead_s"] + (prompt_chars / 4.0) / c["prefill_tps"] + n_out / c["decode_tps"]


def expected_tokens(cost_probs, medians_role):
    return float(sum(p * medians_role[b] for p, b in zip(cost_probs, COST_BUCKETS, strict=True)))


LEGACY_ROUTE = {"simple_worker": "frontdoor", "hard_code_math": "coder_escalation",
                "architect_consult": "architect_general", "uncertain": "architect_general"}


def _summ(rows, choose, hw):
    n = len(rows)
    acc = lat = wall = 0.0
    for i, row in enumerate(rows):
        role = choose(i, row)
        m = row["models"][role]
        acc += bool(m["pass"])
        lat += predicted_latency(hw, role, row["prompt_chars"], m["tokens_generated"])
        wall += m["latency_ms"] / 1000.0
    return {"n": n, "acc": acc / n, "latency_s": lat / n, "wall_latency_s": wall / n} if n else None


def _oracle(hw):
    def choose(_, row):
        def cost(r):
            return predicted_latency(hw, r, row["prompt_chars"], row["models"][r]["tokens_generated"])
        passing = [r for r in ROLES if row["models"][r]["pass"]] or list(ROLES)
        return min(passing, key=cost)
    return choose


def simulate_pareto(rows, pass_prob, cost_probs, medians, hw, lambdas=LAMBDAS, legacy_roles=None):
    """Route each row to argmax_m P(pass) - lambda * E[T]; realise accuracy/latency from paired ground truth.

    rows: val_paired_4way rows; pass_prob[i][role]; cost_probs[i][role] (4 bucket probabilities).
    """
    expected = [{r: predicted_latency(hw, r, row["prompt_chars"], expected_tokens(cost_probs[i][r], medians[r]))
                 for r in ROLES} for i, row in enumerate(rows)]

    def route(lam):
        return [max(ROLES, key=lambda r: pass_prob[i][r] - lam * expected[i][r]) for i in range(len(rows))]

    routes = {lam: route(lam) for lam in lambdas}
    groups = {"overall": list(range(len(rows)))}
    for i, row in enumerate(rows):
        groups.setdefault(row["tier"], []).append(i)

    def block(idx):
        sub = [rows[i] for i in idx]
        out = {
            "solo": {r: _summ(sub, lambda _i, _r, r=r: r, hw) for r in ROLES},
            "oracle": _summ(sub, _oracle(hw), hw), "v7_curve": [],
        }
        if legacy_roles is not None:
            out["legacy_route_tier"] = _summ(sub, lambda j, _r: legacy_roles[idx[j]], hw)
        qwen = out["solo"]["frontdoor"]
        for lam in lambdas:
            point = _summ(sub, lambda j, _r, lam=lam: routes[lam][idx[j]], hw)
            point["lambda"] = lam
            point["route_share"] = {r: sum(routes[lam][i] == r for i in idx) / len(idx) for r in ROLES}
            point["dominates_solo_qwen4"] = bool(
                point["acc"] > qwen["acc"] and point["latency_s"] < qwen["latency_s"])
            point["dominates_solo_qwen4_wall"] = bool(
                point["acc"] > qwen["acc"] and point["wall_latency_s"] < qwen["wall_latency_s"])
            out["v7_curve"].append(point)
        out["exists_dominating_point_vs_solo_qwen4"] = any(p["dominates_solo_qwen4"] for p in out["v7_curve"])
        out["exists_dominating_point_vs_solo_qwen4_wall"] = any(
            p["dominates_solo_qwen4_wall"] for p in out["v7_curve"])
        return out

    result = {"overall": block(groups["overall"]),
              "per_tier": {t: block(groups[t]) for t in sorted(groups) if t != "overall"}}
    result["exists_dominating_point_vs_solo_qwen4"] = result["overall"]["exists_dominating_point_vs_solo_qwen4"]
    result["lambdas"] = list(lambdas)
    return result


def routing_inputs(paired_logits, temperatures, platt, calibration="platt"):
    """Calibrated P(pass), cost bucket probabilities and legacy route_tier role per paired row."""
    import numpy as np

    pass_prob, cost_probs, legacy = [], [], []
    for heads in paired_logits:
        pp, cp = {}, {}
        for role in ROLES:
            head, cost_head = f"pre_routing_cap_cost.cap_{role}", f"pre_routing_cap_cost.cost_{role}"
            logits = np.asarray(heads[head], dtype=np.float64)[None, :]
            if calibration == "platt" and head in platt:
                pp[role] = float(platt_probs(logits, platt[head]["a"], platt[head]["b"])[0, 0])
            else:
                pp[role] = float(softmax(logits, temperatures.get(head, 1.0))[0, 0])
            cp[role] = softmax(np.asarray(heads[cost_head], dtype=np.float64), temperatures.get(cost_head, 1.0)).tolist()
        tier_head = "pre_routing_cap_cost.route_tier"
        tier = head_options(tier_head)[int(np.argmax(heads[tier_head]))]
        pass_prob.append(pp), cost_probs.append(cp), legacy.append(LEGACY_ROUTE[tier])
    return pass_prob, cost_probs, legacy


# ------------------------------------------------------------------ tiny CPU backend (dry-run)
def projection_names():
    names = []
    for layer in range(32):
        names.extend(f"layers.{layer}.mlp.{name}" for name in MLP_PROJECTIONS)
        if layer % 4 == 3:
            names.extend(f"layers.{layer}.self_attn.{name}" for name in FULL_PROJECTIONS)
        else:
            names.extend(f"layers.{layer}.linear_attn.{name}" for name in DELTA_PROJECTIONS)
    return names


class _TinyState:
    def __init__(self, ids, lead):
        self.ids, self.lead = ids, lead


class TinyPrompt:
    """Byte-level stand-in for model.prompt (same state/questions surface as MOBIUS)."""

    def state(self, text, listed=None):
        return _TinyState(list(text.encode("utf-8"))[:400], [])

    def questions(self, questions):
        return [list(q["instructions"].encode("utf-8"))[:200] for q in questions]


class TinyBackend:
    """Frozen random tiny network with 248 rank-16 LoRA projections (CPU, deterministic)."""

    name, device_kind, dim = "tiny-cpu-dryrun", "cpu", 32

    def __init__(self, seed=42, rank=RANK, alpha=ALPHA):
        import torch

        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.randn(256, self.dim, generator=g) * 0.6
        self.w = torch.randn(self.dim, self.dim, generator=g) / math.sqrt(self.dim)
        self.readout = torch.randn(5, self.dim, generator=g) * 0.8
        self.scale, self.rank = alpha / rank, rank
        self.prompt = TinyPrompt()
        self.factors = {}
        for name in projection_names():
            self.factors[f"text.{name}.lora_a"] = torch.nn.Parameter(torch.zeros(rank, self.dim))
            self.factors[f"text.{name}.lora_b"] = torch.nn.Parameter(torch.zeros(self.dim, rank))
        self.reset_lora(seed)

    def reset_lora(self, seed):
        import torch

        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for key, p in self.factors.items():
                if key.endswith(".lora_a"):
                    p.copy_(torch.empty_like(p).uniform_(-1, 1, generator=g) / math.sqrt(self.dim))
                else:
                    p.zero_()
                p.grad = None

    def logits(self, enc, adapter=None):
        import torch

        hs = self.emb[torch.tensor(enc.state)].mean(0)
        hq = torch.stack([self.emb[torch.tensor(b)].mean(0) for b, _ in enc.questions])
        h = torch.tanh((hs + hq) @ self.w.T)
        if adapter == ADAPTER:
            a = torch.stack([v for k, v in self.factors.items() if k.endswith(".lora_a")])
            b = torch.stack([v for k, v in self.factors.items() if k.endswith(".lora_b")])
            z = torch.einsum("prk,qk->qpr", a, h)
            h = h + self.scale * torch.einsum("pdr,qpr->qd", b, z) / 8.0
        return tuple(self.readout[:size] @ h[i] for i, (_, size) in enumerate(enc.questions))


# ------------------------------------------------------------------ real backend (A100)
def differentiable_inverse(below):
    import torch

    orig_dtype = below.dtype
    b32 = below.float()
    eye = torch.eye(b32.shape[-1], dtype=torch.float32, device=b32.device)
    out = torch.linalg.solve_triangular(
        eye + b32.tril(-1), eye.expand_as(b32), upper=False, unitriangular=True,
    )
    return out.to(orig_dtype)


def differentiable_delta_rule(
    q, k, v, fade, beta, memory, text, each, inverse_fn,
):
    import torch

    fade, sizes = fade.cumsum(-1), [v.shape[-1], k.shape[-1]]
    diff = fade[..., None] - fade[..., None, :]
    tril_mask = torch.ones(diff.shape[-2:], dtype=torch.bool, device=diff.device).tril()
    left = diff.masked_fill(~tril_mask, float("-inf")).exp()
    since = fade.exp()[..., None]
    solve = inverse_fn(beta[..., None] * left * (k @ k.mT)) * beta[..., None, :]
    reads, writes, ends = q @ k.mT * left, (k * left[..., -1, :, None]).mT, since[..., -1:, :]
    out = torch.empty_like(v)
    if memory is None:
        memory = v.new_zeros(v.shape[1] * v.shape[2], *sizes[::-1])
    if text:
        its = slice(text)
        both = solve[its] @ torch.cat([v[its], since[its] * k[its]], -1)
        (gets, turned), (write, lost) = ((x[its] @ both).split(sizes, -1) for x in (reads, writes))
        keep, starts = ends[its] * torch.eye(sizes[1], device=k.device) - lost, [memory]
        for fixed, kept in zip(write.flatten(1, 2), keep.flatten(1, 2)):
            starts.append(torch.baddbmm(fixed, kept, starts[-1]))
        memory = starts.pop()
        out[its] = gets + (since[its] * q[its] - turned) @ torch.stack(starts).unflatten(
            1, v.shape[1:3]
        )
    if len(v) > text:
        start, form = memory.unflatten(0, v.shape[1:3]), "chotk,hskv->chstv"
        for n in range(each):
            its = slice(text + n, None, each)
            seen, known = (since[its] * torch.einsum(form, x[its], start) for x in (q, k))
            u = solve[its] @ (v[its] - known)
            out[its] = seen + reads[its] @ u
            if n + 1 < each:
                start, form = ends[its] * start + writes[its] @ u, "chotk,chskv->chstv"
    return out, memory


def patch_inverse(network_module, device):
    import torch

    original = network_module.inverse
    original_delta = getattr(network_module, "delta_rule", None)
    generator = torch.Generator(device=device).manual_seed(704)
    probes = [
        torch.randn(2, 2, size, size, device=device, generator=generator) * 0.1
        for size in (8, 64)
    ]
    error = max((differentiable_inverse(x) - original(x)).abs().max().item() for x in probes)
    if not math.isfinite(error) or error > 1e-5:
        raise AssertionError(f"triangular inverse parity failed: {error}")

    def inverse(below):
        # Preserve native inference arithmetic for frozen prefixes and adapter-OFF reads.
        if below.requires_grad:
            return differentiable_inverse(below)
        return original(below)

    network_module.inverse = inverse
    if original_delta is not None:
        def delta_rule(q, k, v, fade, beta, memory, text, each):
            if torch.is_grad_enabled() and any(
                t.requires_grad for t in (q, k, v, fade, beta)
            ):
                return differentiable_delta_rule(
                    q, k, v, fade, beta, memory, text, each, inverse,
                )
            return original_delta(q, k, v, fade, beta, memory, text, each)

        network_module.delta_rule = delta_rule
    return error


def lora_forward(base_forward, projection, scale, x, adapter=None, read=None):
    from torch.nn import functional

    product = base_forward(x, adapter, read)
    if adapter == ADAPTER:
        down = functional.linear(x.float(), projection.lora_a)
        delta = functional.linear(down, projection.lora_b * scale)
        product = product + delta.to(product.dtype)
    return product


def attach_lora(model, linear_type, rank, alpha, expected_count=None):
    import torch
    from torch import nn

    projections = {
        name: module for name, module in model.network.named_modules()
        if isinstance(module, linear_type) and name.rsplit(".", 1)[-1] in TARGETS
    }
    if not projections or (expected_count is not None and len(projections) != expected_count):
        raise ValueError(f"found {len(projections)} target projections; expected {expected_count}")
    if expected_count == PROJECTION_COUNT and set(projections) != set(projection_names()):
        raise ValueError("MOBIUS projection names differ from the GGUF contract")
    if any(hasattr(proj, "lora_a") or ADAPTER in proj.adapters for proj in projections.values()):
        raise ValueError(f"{ADAPTER} is already attached")
    model.requires_grad_(False)
    model.readout.requires_grad_(False)
    factors = {}
    for name, projection in projections.items():
        down = torch.empty(rank, projection.width, device=projection.weight.device, dtype=torch.float32)
        up = torch.empty(projection.out, rank, device=down.device, dtype=torch.float32)
        projection.lora_a = nn.Parameter(down)
        projection.lora_b = nn.Parameter(up)
        projection.forward = partial(lora_forward, projection.forward, projection, alpha / rank)
        factors[f"text.{name}.lora_a"] = projection.lora_a
        factors[f"text.{name}.lora_b"] = projection.lora_b
    return factors


def reset_lora(factors, seed):
    import torch

    device = next(iter(factors.values())).device
    generator = torch.Generator(device=device).manual_seed(seed)
    for key, parameter in factors.items():
        if key.endswith(".lora_a"):
            torch.nn.init.kaiming_uniform_(parameter, a=math.sqrt(5), generator=generator)
        else:
            torch.nn.init.zeros_(parameter)
        parameter.grad = None


def checkpoint_layer(forward, x, run, turn, note, adapter):
    import torch
    from torch.utils.checkpoint import checkpoint

    if adapter == ADAPTER and torch.is_grad_enabled():
        return checkpoint(forward, x, run, turn, note, adapter, use_reentrant=False,
                          preserve_rng_state=False)
    return forward(x, run, turn, note, adapter)


def decision_logits(model, encoded, adapter=None):
    import torch
    from torch.nn import functional

    network = model.network
    with torch.no_grad():
        state_ids = torch.tensor(encoded.state, device=model.readout.device)
        positions = torch.arange(len(encoded.state)).expand(3, -1)
        _, past = network(network.embed_tokens(state_ids), positions, len(encoded.state))
        past = replace(past, notes={key: tuple(value.detach() for value in note) for key, note in past.notes.items()})

    lengths = [len(tokens) for tokens, _ in encoded.questions]
    ids = torch.tensor(
        [token for tokens, _ in encoded.questions for token in tokens],
        device=model.readout.device,
    )
    positions = past.position + torch.cat([torch.arange(length) for length in lengths]).expand(3, -1)
    hidden, _ = network(network.embed_tokens(ids), positions, 0, lengths, past, adapter)
    return tuple(
        functional.linear(hidden[end - 1].float(), model.readout[:size])
        for end, (_, size) in zip(accumulate(lengths), encoded.questions, strict=True)
    )


def install_dependencies():
    requirements = {
        "transformers": "transformers>=5.17.0", "safetensors": "safetensors",
        "huggingface_hub": "huggingface_hub", "tokenizers": "tokenizers", "accelerate": "accelerate",
    }
    missing = []
    for name, requirement in requirements.items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(requirement)
        else:
            if name == "transformers":
                parts = version.split(".")
                numeric = tuple(int(p) for p in parts[:2] if p.isdigit())
                if len(numeric) < 2 or numeric < (5, 17):
                    missing.append(requirement)
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        for mod_name in tuple(sys.modules):
            if mod_name == "transformers" or mod_name.startswith("transformers."):
                del sys.modules[mod_name]
        importlib.invalidate_caches()


def load_model():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("training requires a BF16-capable GPU and a GPU-enabled PyTorch build")
    install_dependencies()
    from huggingface_hub import snapshot_download
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    folder = Path(snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=["*.json", "*.safetensors", "*.py"],
        ignore_patterns=["extensions/*", "jev/*", "vision/*"],
    ))
    if json.loads((folder / "FINGERPRINT.json").read_text(encoding="utf-8"))["core"] != CORE_FINGERPRINT:
        raise ValueError("downloaded MOBIUS core fingerprint differs from the expected fingerprint")
    model_class = get_class_from_dynamic_module(
        "modeling_mobius.MobiusModel", MODEL_ID, revision=REVISION, code_revision=REVISION,
    )
    model = model_class.from_pretrained(
        folder, revision=REVISION, device_map="cuda", dtype=torch.bfloat16, extensions=False,
    )
    verify_code_readout(model, json.loads((folder / "decision_config.json").read_text(encoding="utf-8")))
    if model.extensions or model.readout.dtype != torch.float32 or len(model.network.layers) != 32:
        raise ValueError("unexpected MOBIUS core layout")
    network_module = sys.modules[type(model.network).__module__]
    if sum((end - start) * len(laps) for start, end, laps in model.network.way) != 44:
        raise ValueError("expected 44 logical layer passes")
    return model, network_module


def verify_code_readout(model, rules):
    ids = rules["code_token_ids"]
    prompt = model.prompt
    encoded = [prompt.text.encode(code, add_special_tokens=False).ids for code in prompt.codes]
    if (rules["format_id"] != "d4-code-readout-v1"
            or hashlib.sha256(compact_json(ids).encode()).hexdigest() != CODE_TOKEN_IDS_SHA256
            or encoded != [[i] for i in ids]
            or model.readout.shape != (len(ids), model.network.embed_tokens.embedding_dim)
            or model.most_listed < max(map(len, QUESTIONS.values()))):
        raise ValueError("unexpected MOBIUS code readout or question-list configuration")


class RealBackend:
    device_kind = "cuda"

    def __init__(self, seed, rank, alpha):
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model, network_module = load_model()
        self.parity = patch_inverse(network_module, self.model.device)
        self.factors = attach_lora(self.model, network_module.Linear, rank, alpha,
                                   expected_count=PROJECTION_COUNT)
        for layer in self.model.network.layers:
            layer.forward = partial(checkpoint_layer, layer.forward)
        self.prompt, self.name = self.model.prompt, f"{MODEL_ID}@{REVISION[:8]}"

    def reset_lora(self, seed):
        reset_lora(self.factors, seed)

    def logits(self, enc, adapter=None):
        return decision_logits(self.model, enc, adapter)


# ------------------------------------------------------------------ training
def sdpa_math_context(enabled):
    """Force the MATH SDPA backend (bit-exact on CUDA) during the smoke; no-op if unavailable."""
    if not enabled:
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.MATH)
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def row_loss(backend, enc):
    import torch
    from torch.nn import functional

    if not enc.labels:  # missing-head masking: nothing to score -> zero loss
        return torch.zeros(())
    weights = enc.label_weights or (1.0,) * len(enc.labels)
    losses = [
        functional.cross_entropy(lg.float()[None], lg.new_tensor([t], dtype=torch.long)) * w
        for lg, t, w in zip(backend.logits(enc, ADAPTER), enc.labels, weights, strict=True)
    ]
    return torch.stack(losses).mean() * enc.weight


def cpu_factors(factors):
    return {k: p.detach().to("cpu", copy=True).contiguous() for k, p in factors.items()}


def factor_hash(factors):
    h = hashlib.sha256()
    for key in sorted(factors):
        t = factors[key].detach().to("cpu").float().contiguous()
        h.update(key.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def cosine_multiplier(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return (1 + math.cos(math.pi * progress)) / 2


def build_order(n, steps, grad_accum, seed):
    import numpy as np

    rng, order = np.random.default_rng(seed), []
    while len(order) < steps * grad_accum:
        order.extend(rng.permutation(n).tolist())
    return order


def run_steps(backend, rows, optimizer, batches, start, end, lr, total, warmup, budget=None):
    import torch

    params, losses = list(backend.factors.values()), []
    for step in range(start, end):
        if budget is not None:
            budget.check("training")
        optimizer.zero_grad(set_to_none=True)
        batch = [index for index in batches[step] if rows[index].labels]
        if not batch:
            raise ValueError("optimizer batch has no observed labels")
        step_loss = 0.0
        for index in batch:
            loss = row_loss(backend, rows[index])
            if not torch.isfinite(loss).item():
                raise FloatingPointError("nonfinite training loss")
            (loss / len(batch)).backward()
            step_loss += loss.detach().item() / len(batch)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = lr * cosine_multiplier(step, total, warmup)
        optimizer.step()
        losses.append(step_loss)
    return losses


def resume_smoke(backend, rows, args, smoke=True):
    """20 straight steps vs 10 + checkpoint/restore + 10: factors must match bit-for-bit."""
    import torch

    total, half, ga = 20, 10, args.smoke_grad_accum
    order = build_order(len(rows), total, ga, args.seed)
    batches = [order[i:i + ga] for i in range(0, total * ga, ga)]
    make_opt = partial(torch.optim.AdamW, list(backend.factors.values()), lr=args.lr, weight_decay=0.01)
    kwargs = {"lr": args.lr, "total": total, "warmup": 1}
    started = time.monotonic()
    checkpoint_dir = getattr(args, "checkpoint_dir", None)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v7-resume-", dir=checkpoint_dir) as directory, sdpa_math_context(smoke):
        backend.reset_lora(args.seed)
        opt = make_opt()
        run_steps(backend, rows, opt, batches, 0, total, **kwargs)
        full = cpu_factors(backend.factors)

        backend.reset_lora(args.seed)
        opt = make_opt()
        run_steps(backend, rows, opt, batches, 0, half, **kwargs)
        path = Path(directory) / "step_10.pt"
        torch.save({"factors": cpu_factors(backend.factors), "optimizer": opt.state_dict()}, path)
        del opt
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        backend.reset_lora(args.seed + 1)  # destroy live state, as after a process restart
        with torch.no_grad():
            for key, p in backend.factors.items():
                p.copy_(checkpoint["factors"][key])
        opt = make_opt()
        opt.load_state_dict(checkpoint["optimizer"])
        run_steps(backend, rows, opt, batches, half, total, **kwargs)
        resumed = cpu_factors(backend.factors)
    diffs = {k: float((full[k].float() - resumed[k].float()).abs().max()) for k in full}
    worst = max(diffs, key=diffs.get)
    exact = factor_hash(full) == factor_hash(resumed)
    cuda = backend.device_kind == "cuda"
    passed = exact or (cuda and diffs[worst] <= 1e-5)
    backend.reset_lora(args.seed)
    return {
        "steps": total, "resume_at": half, "grad_accum": ga, "exact_hash_match": exact,
        "hash_straight": factor_hash(full), "hash_resumed": factor_hash(resumed),
        "max_abs_diff": diffs[worst], "max_abs_diff_tensor": worst, "passed": bool(passed),
        "tolerance": "exact" if not cuda else "exact or <=1e-5 (1 ULP op drift)",
        "sdpa_backend": "MATH" if smoke else "default", "seconds": time.monotonic() - started,
    }


def train_adapter(backend, rows, args, budget):
    import numpy as np
    import torch

    ga = args.grad_accum
    per_epoch = math.ceil(len(rows) / ga)
    total = args.epochs * per_epoch
    rng = np.random.default_rng(args.seed)
    batches = []
    for _ in range(args.epochs):
        order = rng.permutation(len(rows)).tolist()
        batches.extend(order[i:i + ga] for i in range(0, len(rows), ga))
    opt = torch.optim.AdamW(list(backend.factors.values()), lr=args.lr, weight_decay=0.01)
    history = []
    for epoch in range(args.epochs):
        losses = run_steps(backend, rows, opt, batches, epoch * per_epoch, (epoch + 1) * per_epoch,
                           args.lr, total, math.ceil(total * 0.05), budget)
        history.append({"epoch": epoch + 1, "steps": len(losses), "rows": len(rows),
                        "mean_loss": sum(losses) / len(losses)})
        print(f"Epoch {epoch + 1}: loss={history[-1]['mean_loss']:.4f}", flush=True)
    return history


class Budget:
    def __init__(self, seconds, started=None):
        self.end = (time.monotonic() if started is None else started) + seconds

    def check(self, phase):
        if time.monotonic() >= self.end:
            raise TimeoutError(f"time budget expired during {phase}")


def predict(backend, encoded, adapter, budget=None):
    import torch

    groups = defaultdict(list)
    with torch.no_grad():
        for enc in encoded:
            if budget is not None:
                budget.check("evaluation")
            if not enc.labels:
                continue
            for head, values, label in zip(enc.heads, backend.logits(enc, adapter), enc.labels, strict=True):
                groups[head].append(Prediction(values.float().cpu().numpy(), label, enc.pair_id))
    return dict(groups)


def infer_all(backend, encoded, adapter, budget=None):
    import torch

    logits = []
    with torch.no_grad():
        for enc in encoded:
            if budget is not None:
                budget.check("paired evaluation")
            logits.append({head: values.float().cpu().numpy()
                           for head, values in zip(enc.heads, backend.logits(enc, adapter), strict=True)})
    return logits


# ------------------------------------------------------------------ export
def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def adapter_config(args):
    return {
        "name": ADAPTER, "peft_type": "LORA", "task_type": "FEATURE_EXTRACTION", "fork": 0,
        "rank": args.rank, "r": args.rank, "alpha": args.alpha, "lora_alpha": args.alpha,
        "targets": list(TARGETS), "target_modules": list(TARGETS), "projection_count": PROJECTION_COUNT,
        "base_model_name_or_path": MODEL_ID, "model_id": MODEL_ID, "revision": REVISION,
        "core_fingerprint": CORE_FINGERPRINT,
    }


def validate_adapter_dir(directory, real=False):
    """Check both exports against the MOBIUS GGUF projection contract."""
    from safetensors import safe_open

    config = json.loads((directory / "adapter_config.json").read_text())
    if (config["rank"], config["alpha"], config["projection_count"]) != (RANK, ALPHA, PROJECTION_COUNT):
        raise ValueError("adapter_config rank/alpha/projection_count mismatch")
    projections = [f"text.{name}" for name in projection_names()]
    expected = {f"{key}.{factor}" for key in projections for factor in ("lora_a", "lora_b")}
    for filename in ("adapter.safetensors", "adapter_model.safetensors"):
        with safe_open(directory / filename, framework="pt") as f:
            if len(f.keys()) != TENSOR_COUNT or set(f.keys()) != expected:
                raise ValueError(f"{filename}: unexpected projection names or tensor count")
            for key in projections:
                name = key.rsplit(".", 1)[-1]
                for factor, axis in (("lora_a", 0), ("lora_b", 1)):
                    shape = f.get_slice(f"{key}.{factor}").get_shape()
                    if len(shape) != 2 or shape[axis] != RANK:
                        raise ValueError(f"{key}.{factor}: expected a matrix of rank dimension {RANK}")
                    if real and name in TILED_AXES:
                        tiled_factor, tiled_axis, length = TILED_AXES[name]
                        if factor == tiled_factor and shape[tiled_axis] != length:
                            raise ValueError(f"{key}.{factor}: unexpected grouped-head axis")
    return True


def export_bundle(out_dir, out_tar, factors, args, calibration, pareto, receipt):
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tensors = cpu_factors(factors)
    if len(tensors) != TENSOR_COUNT:
        raise ValueError(f"expected {TENSOR_COUNT} tensors, got {len(tensors)}")
    save_file(tensors, out_dir / "adapter_model.safetensors")
    save_file(tensors, out_dir / "adapter.safetensors")  # name read by convert_mobius_lora_to_gguf.py
    config = {**adapter_config(args), "sha256": sha256_file(out_dir / "adapter_model.safetensors")}
    write_json(out_dir / "adapter_config.json", config)
    validate_adapter_dir(out_dir, real=args.mode == "real")
    write_json(out_dir / "mobius_dm_v7_calibration.json", calibration)
    write_json(out_dir / "pareto_frontier.json", pareto)
    write_json(out_dir / "receipt.json", {**receipt, "adapter_config": config})
    files = sorted(p for p in out_dir.iterdir() if p.name != "SHA256SUMS" and p.is_file())
    (out_dir / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files), encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=out_tar.parent) as tmp:
        archive = Path(tmp) / "bundle.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=3) as bundle:
            for p in [*files, out_dir / "SHA256SUMS"]:
                bundle.add(p, arcname=p.name)
        os.replace(archive, out_tar)
    return [p.name for p in files] + ["SHA256SUMS"]


# ------------------------------------------------------------------ synthetic dry-run data
def make_synthetic_splits(seed=7, sizes=None):
    """Learnable synthetic dataset with planted difficulty; some label heads randomly dropped."""
    import random

    rng = random.Random(seed)
    sizes = sizes or {"train": 36, "calib": 60, "val": 48, "hardneg_val": 8, "val_paired_4way": 48}
    cap_level = {"worker_fast": 0, "frontdoor": 1, "coder_escalation": 2, "architect_general": 3}
    counter = [0]

    def base(split):
        counter[0] += 1
        d = rng.randint(0, 3)
        qid = f"{split}-q{counter[0]}"
        prompt = f"task level{d} item {qid} " + "x" * rng.randint(10, 400)
        tokens = {r: int(rng.uniform(20, 300) * (1 + d) * (1 + cap_level[r] * 0.3)) for r in ROLES}
        passes = {r: rng.random() < (0.92 if d <= cap_level[r] else 0.08) for r in ROLES}
        return d, qid, prompt, tokens, passes

    def yn(v):
        return "yes" if v else "no"

    def drop(labels, p=0.15):
        kept = {k: v for k, v in labels.items() if rng.random() > p}
        return kept or dict(list(labels.items())[:1])

    def decision_row(split, edge):
        d, qid, prompt, tokens, passes = base(split)
        feats = {"prompt": prompt, "prompt_chars": len(prompt), "tier": f"T{d + 1}"}
        meta = {"question_id": qid, "group_key": f"g-{qid}", "sample_weight": 1.0,
                "tokens_generated": dict(tokens)}
        if edge == "pre_routing_cap_cost":
            labels = {f"cap_{r}": yn(passes[r]) for r in ROLES}
            labels |= {f"cost_{r}": bucket_for_tokens(tokens[r]) for r in ROLES}
            labels |= {"fast_worker_gate": yn(passes["worker_fast"]),
                       "route_tier": ("simple_worker", "simple_worker", "hard_code_math", "architect_consult")[d]}
        else:
            ok = passes["frontdoor"] if edge == "post_frontdoor" else passes["coder_escalation"]
            feats["answer"] = f"answer-{'good' if ok else 'bad'}-{qid}"
            if edge == "post_specialist":
                feats["executing_role"] = "coder_escalation"
            key = edge
            labels = {"verdict_correct": yn(ok),
                      key: ("accept", "escalate")[not ok] if edge == "post_frontdoor"
                      else ("accept", "reinvestigate")[not ok],
                      "rescue_architect_general": yn(passes["architect_general"] and not ok)}
            if edge == "post_frontdoor":
                labels["rescue_coder_escalation"] = yn(passes["coder_escalation"] and not ok)
        return {"edge": edge, "split": split, "features": feats, "labels": drop(labels), "metadata": meta}

    def decision_rows(split, n):
        edges = list(QUESTIONS)
        return [decision_row(split, edges[i % 3]) for i in range(n)]

    out = {s: decision_rows(s, sizes[s]) for s in ("train", "calib", "val")}
    hard = []
    for i in range(sizes["hardneg_val"] // 2):
        for label in ("accept", "reinvestigate"):
            row = decision_row("hardneg_val", "post_specialist")
            row["labels"] = {"post_specialist": label}
            row["metadata"]["pair_id"] = f"pair{i}"
            hard.append(row)
    out["hardneg_val"] = hard
    paired = []
    for _ in range(sizes["val_paired_4way"]):
        d, qid, prompt, tokens, passes = base("val_paired_4way")
        hw = HW_CONSERVATIVE
        paired.append({
            "question_id": qid, "group_key": f"g-{qid}", "tier": f"T{d + 1}", "prompt_chars": len(prompt),
            "features": {"prompt": prompt, "prompt_chars": len(prompt), "tier": f"T{d + 1}"},
            "models": {r: {"pass": passes[r], "tokens_generated": tokens[r],
                           "latency_ms": 1000 * predicted_latency(hw, r, len(prompt), tokens[r]) * rng.uniform(0.8, 1.3)}
                       for r in ROLES},
        })
    out["val_paired_4way"] = paired
    return out


def write_splits(directory, splits):
    directory.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (directory / SPLIT_FILES[split]).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ------------------------------------------------------------------ pipeline
def run_pipeline(args, backend, splits, digests, summary, started):

    budget = Budget(args.max_runtime_sec, started)
    prompt = backend.prompt
    sw = args.safety_weights
    train = [encode_row(prompt, r, weighted=True, safety_weights=sw) for r in splits["train"]]
    enc = {s: [encode_row(prompt, r) for r in splits.get(s, [])] for s in ("calib", "val", "hardneg_val")}
    paired_rows = splits["val_paired_4way"]
    paired_enc = [encode_paired(prompt, r) for r in paired_rows]
    masked = sum(len(QUESTIONS[r["edge"]]) - len(row_prompt(r)[2]) for r in splits["train"])

    print("20/10 resume smoke", flush=True)
    smoke = resume_smoke(backend, train, args, smoke=True)
    if not smoke["passed"]:
        raise AssertionError(f"20/10 resume smoke failed: {smoke}")

    print("Zero-shot baseline", flush=True)
    base = {s: predict(backend, rows, None, budget) for s, rows in enc.items()}
    checked = enc["val"][:16]
    frozen_before = [[v.tolist() for v in backend.logits(e, None)] for e in checked]

    print("Training", flush=True)
    history = train_adapter(backend, train, args, budget)
    adapted = {s: predict(backend, rows, ADAPTER, budget) for s, rows in enc.items()}
    adapted_paired = infer_all(backend, paired_enc, ADAPTER, budget)
    frozen_after = [[v.tolist() for v in backend.logits(e, None)] for e in checked]
    frozen_diff = max((abs(a - b) for x, y in zip(frozen_before, frozen_after, strict=True)
                       for p, q in zip(x, y, strict=True) for a, b in zip(p, q, strict=True)), default=0.0)

    temps, platt = fit_calibration(adapted["calib"])          # fit: calib only
    base_temps, base_platt = fit_calibration(base["calib"])
    adapted_val = evaluate_variants(adapted["val"], temps, platt)   # eval: val only
    base_val = evaluate_variants(base["val"], base_temps, base_platt)
    hardneg = hardneg_report(base["hardneg_val"], adapted["hardneg_val"], temps) if enc["hardneg_val"] else {}

    medians = dataset_cost_medians(summary, splits["calib"])
    export_temps = {**temps, **{alias: temps[h] for h, alias in LEGACY_ALIASES.items() if h in temps}}
    calibration = {
        "fit_split": "calib", "eval_split": "val", "rows": {"calib": len(enc["calib"]), "val": len(enc["val"])},
        "bounds": list(TEMP_BOUNDS), "temperature_semantics": "softmax(logits / T); T > 0",
        "temperatures": export_temps, "platt": platt,
        "platt_semantics": "P(first option) = sigmoid(a * (logit_first - logit_second) + b)",
        "head_options": {h: list(head_options(h)) for h in HEADS},
        "cost_bucket_medians": medians, "legacy_aliases": LEGACY_ALIASES,
    }

    pareto = {"routing_calibration": args.routing_calibration, "paired_rows": len(paired_rows),
              "cost_bucket_medians": medians, "regimes": {}}
    pp, cp, legacy = routing_inputs(adapted_paired, temps, platt, args.routing_calibration)
    for regime, hw in HARDWARE.items():
        pareto["regimes"][regime] = {"hardware": hw, **simulate_pareto(
            paired_rows, pp, cp, medians, hw, args.lambdas, legacy)}
    pareto["exists_dominating_point_vs_solo_qwen4"] = {
        k: v["exists_dominating_point_vs_solo_qwen4"] for k, v in pareto["regimes"].items()}

    checks = {
        "resume_smoke": smoke["passed"], "frozen_core": frozen_diff == 0.0,
        "val_nll_improves": adapted_val and macro(adapted_val, "temperature")["nll"] < macro(base_val, "raw")["nll"],
        "hardneg_no_regression": all(h.get("no_regression", True) for h in hardneg.values()),
        "all_val_heads_scored": set(adapted_val) == set(base_val) == set(HEADS),
    }
    receipt = {
        "receipt": RECEIPT, "task": "COLAB-MOBIUS-DM-V7-CAPABILITY-COST-1", "mode": args.mode, "backend": backend.name, "model_id": MODEL_ID, "revision": REVISION,
        "verdict": "GO" if all(checks.values()) else "DROP", "verdict_checks": checks,
        "rows": {s: len(r) for s, r in splits.items()}, "dataset_sha256": digests,
        "masked_question_slots_train": masked, "safety_weights": sw, "heads": list(HEADS),
        "resume_smoke": smoke,
        "training": {"epochs": args.epochs, "lr": args.lr, "grad_accum": args.grad_accum, "seed": args.seed,
                     "rank": args.rank, "alpha": args.alpha, "history": history, "train_rows": len(train),
                     "max_length": MAX_LENGTH, "base_dtype": "bf16" if args.mode == "real" else "fp32",
                     "gradient_checkpointing": args.mode == "real",
                     "trainable_parameters": sum(p.numel() for p in backend.factors.values())},
        "non_interference": {"rows": len(checked), "max_abs_logit_diff": frozen_diff},
        "metrics_val": {
            "base": {"per_head": base_val, "macro_raw": macro(base_val, "raw"),
                     "macro_temperature": macro(base_val, "temperature")},
            "adapted": {"per_head": adapted_val, "macro_raw": macro(adapted_val, "raw"),
                        "macro_temperature": macro(adapted_val, "temperature"),
                        "macro_platt": macro(adapted_val, "platt")},
        },
        "hardneg_val": hardneg, "calibration": calibration,
        "pareto_summary": {"exists_dominating_point_vs_solo_qwen4": pareto["exists_dominating_point_vs_solo_qwen4"]},
        "seconds": time.monotonic() - started,
    }
    if args.mode == "real":
        import torch

        receipt["runtime"] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    files = export_bundle(args.out_dir, args.out_tar, backend.factors, args, calibration, pareto, receipt)
    receipt["exported_files"] = files
    print(f"{receipt['verdict']}: {args.out_tar}", flush=True)
    return receipt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "real"), default="dry-run")
    parser.add_argument("--dataset-dir", "--data-dir", dest="data_dir", type=Path,
                        default=Path("/content/dm_lora_v7_train"))
    parser.add_argument("--out-tar", type=Path, default=Path("/content/mobius_flash_dmlora_v7_out.tar.gz"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--smoke-grad-accum", type=int, default=None)
    parser.add_argument("--rank", type=int, default=RANK)
    parser.add_argument("--alpha", type=int, default=ALPHA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-runtime-sec", type=float, default=4500)
    parser.add_argument("--routing-calibration", choices=("platt", "temperature"), default="platt")
    parser.add_argument("--safety-weights-json", default=None,
                        help='JSON {"edge.head:label": weight}; default post_frontdoor escalate=1.5, '
                             "post_specialist reinvestigate=1.5, cap_worker_fast no=1.35")
    args = parser.parse_args(argv)
    dry = args.mode == "dry-run"
    args.epochs = 2 if args.epochs is None else args.epochs
    args.lr = (5e-3 if dry else 2e-4) if args.lr is None else args.lr
    args.grad_accum = (4 if dry else 8) if args.grad_accum is None else args.grad_accum
    args.smoke_grad_accum = 2 if args.smoke_grad_accum is None else args.smoke_grad_accum
    args.lambdas = LAMBDAS
    args.safety_weights = json.loads(args.safety_weights_json) if args.safety_weights_json else dict(DEFAULT_SAFETY_WEIGHTS)
    if (args.rank, args.alpha) != (RANK, ALPHA):
        parser.error("rank/alpha are pinned to 16/32 by the :8198 zero-rebuild contract")
    for name in ("epochs", "lr", "grad_accum", "smoke_grad_accum", "max_runtime_sec"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if any(not math.isfinite(w) or w <= 0 for w in args.safety_weights.values()):
        parser.error("safety weights must be finite and positive")
    args.out_dir = args.out_dir or args.out_tar.with_name(args.out_tar.name.split(".")[0] + "_files")
    return args


def main(argv=None):
    started = time.monotonic()
    args = parse_args(argv)
    if args.mode == "dry-run":
        import torch

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="v7-dry-") as tmp:
            write_splits(Path(tmp), make_synthetic_splits(args.seed))
            splits, digests, summary = load_splits(tmp)
        return run_pipeline(args, TinyBackend(args.seed, args.rank, args.alpha), splits, digests, summary, started)
    splits, digests, summary = load_splits(args.data_dir)
    if not (args.data_dir / "SHA256SUMS").exists():
        raise FileNotFoundError("real mode requires SHA256SUMS in --data-dir")
    return run_pipeline(args, RealBackend(args.seed, args.rank, args.alpha), splits, digests, summary, started)


if __name__ == "__main__":
    main()
