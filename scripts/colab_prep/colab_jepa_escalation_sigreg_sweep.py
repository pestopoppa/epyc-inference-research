"""Standalone Colab runner and standard-library metrics for the JEPA escalation SIGReg sweep."""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

PILOT = "COLAB-JEPA-ESCALATION-SIGREG-SWEEP-1"
FROZEN_SPLIT = "EIR@f75528a86"
MODEL = "BAAI/bge-base-en-v1.5"
LAMBDAS = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
BUNDLE = Path("/content/jepa_a_bundle.tar.gz")
OUTPUT = Path("/content/w7_t6_sigreg_sweep_out.tar.gz")
RECEIPT = "JEPA-ESCALATION-SIGREG-SWEEP-1.json"
CHECKPOINT = "escalation_ranker_best.pt"
DECADE_PILOT = "COLAB-JEPA-ESCALATION-SIGREG-DECADE-1"
DECADE_LAMBDAS = (0.03, 0.06, 0.1, 0.2, 0.3)
DECADE_RECEIPT = "JEPA-ESCALATION-SIGREG-DECADE-1.json"
DECADE_OUTPUT = Path("/content/w7b_t1_sigreg_decade_out.tar.gz")
DECADE_CHECKPOINT = "escalation_ranker_decade_best.pt"
INPUTS = (
    "dm_counterfactual_v3_dropin_train.jsonl",
    "dm_counterfactual_v3_dropin_val.jsonl",
    "gate_shadow_knowline.jsonl",
)
WALL_SECONDS = 600
PACK_RESERVE_SECONDS = 30
DEFAULT_CU_PER_HOUR = 1.75  # L4 Colab Ultra measured billing rate (~1.71 CU/hr in Pilot A).
STAGED_CHECKPOINT = "candidate.pt"
OVERLAP_LIMIT = 0.02
BOOTSTRAP_RESAMPLES = 1000
DEFAULT_CONFIG = {
    "lambdas": LAMBDAS,
    "budget_cap_cu": 0.25,
    "min_auroc_gain": 0.05,
    "min_erank_ratio": 0.11,
    "production_8000_mutation": False,
}
DECADE_CONFIG = {
    "lambdas": DECADE_LAMBDAS,
    "budget_cap_cu": 0.25,
    "min_auroc_gain": 0.07,
    "min_erank_ratio": 0.11,
    "production_8000_mutation": False,
}


def validate_sweep_config(cfg, expected_lambdas=LAMBDAS, min_auroc_floor=0.05):
    """Raise ValueError for configurations outside the fixed sweep protocol."""
    lambdas = cfg.get("lambdas")
    if (not isinstance(lambdas, (list, tuple))
            or any(type(value) not in (int, float) for value in lambdas)
            or tuple(lambdas) != expected_lambdas):
        raise ValueError(f"The exact {len(expected_lambdas)} SIGReg lambdas are required in sweep order")
    for key, low, high in (
        ("budget_cap_cu", 0.0, 0.25),
        ("min_auroc_gain", min_auroc_floor, 1.0),
        ("min_erank_ratio", 0.11, 1.0),
    ):
        value = cfg.get(key)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
    if cfg.get("production_8000_mutation", False) not in (False, 0):
        raise ValueError("Production :8000 mutation is forbidden")


def select_pareto_verdict(sweep_rows, min_auroc_gain=0.05, min_erank_ratio=0.11):
    """Select the eligible row with greatest AUROC, then greatest Recall@1."""
    eligible = [
        row for row in sweep_rows
        if row["auroc_delta"] >= min_auroc_gain
        and row["auroc_ci95_low"] > 0
        and row["erank_ratio"] >= min_erank_ratio
        and row["collapsed"] is False
        and row["shuffled_goal_degrades"] is True
    ]
    best = max(eligible, key=lambda row: (row["auroc"], row["recall_at_1"]), default=None)
    if best is None:
        return {
            "decision": "DUAL_HEAD_SEPARATION",
            "best_lambda": None,
            "recommendation": "Use heavy SIGReg for retrieval and low or zero SIGReg for escalation.",
        }
    return {"decision": "UNIFIED_PARETO_CHECKPOINT", "best_lambda": best["lambda"]}


def filter_13token_overlap(train_texts, eval_texts, n=13, max_overlap_ratio=OVERLAP_LIMIT):
    """Count overlapping window occurrences per evaluation document."""
    if n < 1 or not 0 < max_overlap_ratio <= 1:
        raise ValueError("Invalid overlap window or threshold")

    def windows(text):
        tokens = text.casefold().split()
        return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]

    train_windows = {window for text in train_texts for window in windows(text)}
    kept = []
    dropped = 0
    max_kept = 0.0
    for index, doc in enumerate(eval_texts):
        doc_windows = windows(doc)
        ratio = sum(window in train_windows for window in doc_windows) / max(1, len(doc_windows))
        if ratio < max_overlap_ratio:
            kept.append(index)
            max_kept = max(max_kept, ratio)
        else:
            dropped += 1
    return kept, {"kept": len(kept), "dropped": dropped, "max_kept_overlap": max_kept}


def compute_auroc(y_true, scores):
    """Mann–Whitney AUROC with half credit for ties."""
    if len(y_true) != len(scores) or any(y not in (0, 1) for y in y_true):
        raise ValueError("AUROC requires aligned binary labels and scores")
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if not positives or not negatives:
        raise ValueError("AUROC requires both classes")
    ordered = sorted(zip(scores, y_true))
    rank_sum = 0.0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        rank_sum += sum(label for _, label in ordered[start:end]) * (start + 1 + end) / 2
        start = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _retrieval_ranks(sim_matrix, targets):
    if len(sim_matrix) != len(targets) or not len(targets):
        raise ValueError("Retrieval requires a target for every query")
    ranks = []
    for row, target in zip(sim_matrix, targets):
        score = row[target]
        ranks.append(1 + sum(value > score or (value == score and j < target)
                             for j, value in enumerate(row)))
    return ranks


def _percentile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def paired_bootstrap_delta(y_true, scores_base, scores_cand, metric_fn, n_resamples=BOOTSTRAP_RESAMPLES, seed=42):
    """Resample aligned triples. Stratify AUROC draws to retain both classes."""
    size = len(y_true)
    if not size or len(scores_base) != size or len(scores_cand) != size or n_resamples < 1:
        raise ValueError("Bootstrap requires aligned nonempty data and positive resample count")
    estimate = metric_fn(y_true, scores_cand) - metric_fn(y_true, scores_base)
    strata = [range(size)]
    if metric_fn is compute_auroc:
        strata = [[i for i, label in enumerate(y_true) if label == cls] for cls in (0, 1)]
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_resamples):
        indices = [i for stratum in strata for i in rng.choices(stratum, k=len(stratum))]
        labels = [y_true[i] for i in indices]
        deltas.append(metric_fn(labels, [scores_cand[i] for i in indices])
                      - metric_fn(labels, [scores_base[i] for i in indices]))
    deltas.sort()
    mean = math.fsum(deltas) / n_resamples
    low = _percentile(deltas, 0.025)
    return {
        "delta_mean": mean,
        "delta_observed": estimate,
        "ci95_low": low,
        "ci95_high": _percentile(deltas, 0.975),
    }


def _effective_rank(embeddings, min_erank_ratio=0.11, min_std=1e-3):
    """Compute effective rank from centered covariance eigenvalues."""
    import torch

    if not torch.isfinite(embeddings).all():
        raise ValueError("Embeddings must be finite")
    centered = embeddings.detach().float() - embeddings.float().mean(dim=0)
    stds = centered.square().mean(dim=0).sqrt()
    gram = centered.T @ centered if centered.shape[1] <= centered.shape[0] else centered @ centered.T
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0).tolist()
    mass = math.fsum(eigenvalues)
    probabilities = [value / mass for value in eigenvalues if value > 0]
    erank = math.exp(-math.fsum(p * math.log(p) for p in probabilities)) if mass else 0.0
    ratio = erank / min(centered.shape)
    mean_std = stds.mean().item()
    return {"effective_rank": erank, "erank_ratio": ratio, "mean_std": mean_std,
            "min_std": stds.min().item(), "collapsed": ratio < min_erank_ratio or mean_std < min_std}


def _sigreg_grid():
    # The integrand is even. Integrate the positive half with Gaussian weighting.
    frequencies = [i / 10 for i in range(1, 41)]
    normal_cf = [math.exp(-t * t / 2) for t in frequencies]
    weights = [0.2 * value for value in normal_cf]
    weights[-1] *= 0.5
    return frequencies, normal_cf, weights


@dataclass(frozen=True)
class Transition:
    state: str
    prior: str
    action: str
    goal: str
    skill: str
    escalation: int | None
    overlap_texts: tuple[str, ...]


def _render(value):
    if isinstance(value, dict):
        return "\n".join(f"{key}: {_render(item)}" for key, item in sorted(value.items())
                         if item is not None)
    if isinstance(value, list):
        return "\n".join(map(_render, value))
    return "" if value is None else str(value)


def _transition(row):
    """Adapt explicit transitions, Knowline edge/features/labels, and gate_shadow logs."""
    if "error" in row and "heuristic_action" in row and "features" not in row:
        role = str(row.get("current_role") or "frontdoor")
        cat = str(row.get("failure_category") or "unknown")
        err = _render(row.get("error"))
        state = f"role={role} turn={row.get('turn', 0)} failures={row.get('consecutive_failures', 0)} category={cat}\n{err}"
        prior = state
        goal = f"category={cat} role={role}"
        action = str(row.get("shadow_action") or "retry")
        skill = f"shadow:{role}:{cat}"
        escalation = int(str(row.get("heuristic_action", "")).lower() == "escalate")
        overlap_texts = tuple(dict.fromkeys(text for text in (state, goal, err) if text))
        return Transition(state, prior, action, goal, skill, escalation, overlap_texts)
    features = row.get("features") or {}
    labels = row.get("labels") or {}
    state = _render(row.get("state") or features)
    request = _render(features.get("request"))
    prior = _render(row.get("state") or {
        key: features[key] for key in ("request", "context") if key in features
    }) or state
    next_state = row.get("next_state")
    if next_state is None:
        # Native rows contain an observed candidate or routing context. Outcomes
        # and oracle metadata are kept out of the model input and goal text.
        next_state = features.get("candidate_answer") or features.get("context") or features
    goal = _render(next_state)
    action = _render(row.get("action") or "Advance the current state")
    skill = row.get("skill") or labels.get("skill") or labels.get("route_tier") or row.get("edge")
    decision = labels.get("decision")
    route_tier = labels.get("route_tier")
    escalation = row.get("escalation_label")
    if escalation is None and decision in ("accept", "escalate"):
        escalation = int(decision == "escalate")
    elif escalation is None and isinstance(route_tier, str):
        escalation = int(route_tier in ("architect_consult", "hard_code_math"))
    if escalation not in (None, 0, 1):
        raise ValueError(f"Invalid escalation label: {escalation!r}")
    if not state.strip() or not goal.strip() or not isinstance(skill, str) or not skill:
        raise ValueError("Each row needs state text, an observed goal, and a skill or edge")
    overlap_texts = tuple(dict.fromkeys(text for text in (state, prior, goal, request, action) if text))
    return Transition(state, prior, action, goal, skill, escalation, overlap_texts)


def _read_splits(bundle):
    by_name = {}
    with tarfile.open(bundle, "r:gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name in INPUTS:
                if not member.isfile() or name in by_name:
                    raise ValueError(f"Invalid or duplicate bundle member: {name}")
                with archive.extractfile(member) as stream:
                    by_name[name] = [_transition(json.loads(line)) for line in stream if line.strip()]
    train, val, shadow = (by_name[name] for name in INPUTS)
    if not all((train, val, shadow)):
        raise ValueError("The bundle requires three nonempty splits")
    heldout = list(dict.fromkeys(val + shadow))
    owners = [index for index, row in enumerate(heldout) for _ in row.overlap_texts]
    kept_fields, report = filter_13token_overlap(
        (doc for row in train for doc in row.overlap_texts),
        (doc for row in heldout for doc in row.overlap_texts),
    )
    accepted_fields = set(kept_fields)
    rejected = {owner for i, owner in enumerate(owners) if i not in accepted_fields}
    kept = [row for i, row in enumerate(heldout) if i not in rejected]
    # The first maximum may include clean fields from rejected transitions.
    if rejected:
        _, report = filter_13token_overlap(
            (doc for row in train for doc in row.overlap_texts),
            (doc for row in kept for doc in row.overlap_texts),
        )
    report.update(kept=len(kept), dropped=len(rejected), raw_val=len(val), raw_shadow=len(shadow),
                  duplicates_removed=len(val) + len(shadow) - len(heldout))
    return train, kept, report


def _false_abort_at_recall(labels, scores, recall=0.8):
    """Fraction of negative examples flagged at the highest threshold reaching recall."""
    positives = sorted((score for label, score in zip(labels, scores) if label), reverse=True)
    threshold = positives[math.ceil(recall * len(positives)) - 1]
    return sum(score >= threshold for label, score in zip(labels, scores) if not label) / labels.count(0)


def _mean_metric(_labels, values):
    return math.fsum(values) / len(values)


def _teacher_checksum(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode() + b"\0")
        digest.update(str(value.dtype).encode() + b"\0")
        digest.update(str(tuple(value.shape)).encode() + b"\0")
        digest.update(memoryview(value.detach().cpu().contiguous().view(-1).numpy()).cast("B"))
    return digest.hexdigest()


def _gpu_worker(bundle, directory, epochs, batch_size, preset="baseline"):
    decade = preset == "decade"
    config = DECADE_CONFIG if decade else DEFAULT_CONFIG
    lambdas = DECADE_LAMBDAS if decade else LAMBDAS
    pilot = DECADE_PILOT if decade else PILOT
    checkpoint_name = DECADE_CHECKPOINT if decade else CHECKPOINT
    receipt_name = DECADE_RECEIPT if decade else RECEIPT
    train, heldout, overlap = _read_splits(bundle)
    # Imports and optional installation happen inside the wall-clock-limited worker.
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("The JEPA runner requires a CUDA GPU")
    if importlib.util.find_spec("transformers") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "transformers>=4.45,<5"], check=True)
    from transformers import AutoModel, AutoTokenizer

    skills = sorted({row.skill for row in train})
    unseen = sorted({row.skill for row in heldout} - set(skills))
    if len(skills) < 2:
        raise ValueError("Retrieval requires at least two training skills")
    skill_index = {skill: index for index, skill in enumerate(skills)}
    train_escalation = [i for i, row in enumerate(train) if row.escalation is not None]
    eval_escalation = [i for i, row in enumerate(heldout) if row.escalation is not None]
    train_labels = [train[i].escalation for i in train_escalation]
    eval_labels = [heldout[i].escalation for i in eval_escalation]
    if set(train_labels) != {0, 1} or set(eval_labels) != {0, 1}:
        raise ValueError("Both splits need accept and escalate examples")
    retrieval_indices = [i for i, row in enumerate(heldout) if row.skill in skill_index]
    targets = [skill_index[heldout[i].skill] for i in retrieval_indices]
    if not targets:
        raise ValueError("Held-out data has no skills in the training goal bank")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    from huggingface_hub import HfApi
    revision = HfApi().model_info(MODEL).sha
    if not revision:
        raise RuntimeError("Hugging Face did not return a model revision")
    teacher = AutoModel.from_pretrained(MODEL, revision=revision).float().to(device).requires_grad_(False).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    before = _teacher_checksum(teacher)
    width = teacher.config.hidden_size
    use_bf16 = torch.cuda.is_bf16_supported()

    def tokenize(texts):
        return tokenizer(texts, padding=True, truncation=True, max_length=256,
                         return_tensors="pt", return_special_tokens_mask=True)

    def encode(model, inputs, masked=False):
        tokens = {name: value.to(device) for name, value in inputs.items()}
        special = tokens.pop("special_tokens_mask").bool()
        if masked:
            ids = tokens["input_ids"]
            mask = (torch.rand(ids.shape, device=device) < 0.30) & ~special
            tokens["input_ids"] = ids.masked_fill(mask, tokenizer.mask_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            return model(**tokens).last_hidden_state[:, 0].float()

    def tensor_batches(rows, field):
        return [tokenize([getattr(row, field) for row in rows[i:i + batch_size]])
                for i in range(0, len(rows), batch_size)]

    eval_state_batches = tensor_batches(heldout, "state")
    retrieval_rows = [heldout[i] for i in retrieval_indices]
    eval_prior_batches = tensor_batches(retrieval_rows, "prior")
    eval_action_batches = tensor_batches(retrieval_rows, "action")

    @torch.no_grad()
    def embed(model, batches):
        return torch.cat([encode(model, batch) for batch in batches])

    train_state_batches = tensor_batches(train, "state")
    train_goal_batches = tensor_batches(train, "goal")
    train_states = embed(teacher, train_state_batches)
    eval_states = embed(teacher, eval_state_batches)
    train_actions = embed(teacher, tensor_batches(train, "action"))
    eval_actions = embed(teacher, eval_action_batches)
    teacher_goals = embed(teacher, train_goal_batches)
    goal_groups = [[i for i, row in enumerate(train) if row.skill == skill] for skill in skills]

    def prototypes(goals):
        return torch.stack([goals[indices].mean(dim=0) for indices in goal_groups])

    def evaluate(states_train, states_eval, similarities):
        # Same fixed full-batch linear probe protocol for all arms.
        torch.manual_seed(103)
        probe = nn.Linear(width, 1, device=device)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=0.01)
        x = F.normalize(states_train[train_escalation]) * math.sqrt(width)
        y = torch.tensor(train_labels, dtype=torch.float32, device=device)
        for _ in range(100):
            loss = F.binary_cross_entropy_with_logits(probe(x).flatten(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores = probe(F.normalize(states_eval[eval_escalation]) * math.sqrt(width)).flatten().tolist()
        ranks = _retrieval_ranks(similarities.tolist(), targets)
        hits = [int(rank == 1) for rank in ranks]
        metrics = {
            "escalation_auroc": compute_auroc(eval_labels, scores),
            "false_abort_at_80_recall": _false_abort_at_recall(eval_labels, scores),
            "recall_at_1": _mean_metric(None, hits),
            "mrr": _mean_metric(None, [1 / rank for rank in ranks]),
            "effective_rank": _effective_rank(states_eval),
        }
        return metrics, scores, hits, probe

    baseline, base_scores, base_hits, _ = evaluate(
        train_states, eval_states,
        F.normalize(embed(teacher, eval_prior_batches)) @ F.normalize(prototypes(teacher_goals)).T,
    )
    sweep_rows = []

    def bootstrap(scores, hits):
        return {
            "escalation_auroc": paired_bootstrap_delta(eval_labels, base_scores, scores, compute_auroc),
            "recall_at_1": paired_bootstrap_delta(targets, base_hits, hits, _mean_metric),
        }

    frequencies, normal_cf, weights = [torch.tensor(values, device=device) for values in _sigreg_grid()]

    def sigreg(states, generator):
        directions = F.normalize(torch.randn(32, width, device=device, generator=generator), dim=1)
        phase = (states @ directions.T).unsqueeze(-1) * frequencies
        return (((phase.cos().mean(dim=0) - normal_cf).square()
                 + phase.sin().mean(dim=0).square()) * weights).sum(dim=-1).mean()

    train_texts = [row.prior for row in train]
    goal_texts = [row.goal for row in train]
    train_skills = torch.tensor([skill_index[row.skill] for row in train], device=device)
    skill_order = list(range(len(skills)))
    random.Random(713).shuffle(skill_order)
    permutation = list(range(len(skills)))
    for original, wrong in zip(skill_order, skill_order[1:] + skill_order[:1]):
        permutation[original] = wrong
    query_indices = list(range(len(targets)))
    for strength in lambdas:
        print(f"{pilot} training lambda={strength:g}", flush=True)
        torch.manual_seed(42)
        rng = random.Random(42)
        student = copy.deepcopy(teacher)
        # Fine-tune the top four BERT layers and store only their replacement weights.
        for layer in student.encoder.layer[-4:]:
            layer.requires_grad_(True)
        predictor = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                  nn.Linear(width, width)).to(device)
        optimizer = torch.optim.AdamW([
            {"params": [p for p in student.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": predictor.parameters(), "lr": 3e-4},
        ])
        projection_rng = torch.Generator(device=device).manual_seed(797)
        for _ in range(epochs):
            order = list(range(len(train)))
            rng.shuffle(order)
            student.train()
            for offset in range(0, len(order), batch_size):
                indices = order[offset:offset + batch_size]
                inputs = tokenize([train_texts[i] for i in indices])
                with torch.no_grad():
                    student_goals = encode(student, tokenize([goal_texts[i] for i in indices]))
                state = encode(student, inputs)
                actions = train_actions[indices]
                prediction = predictor(torch.cat((state, actions), dim=1))
                masked_pred = predictor(torch.cat((encode(student, inputs, masked=True), actions), dim=1))
                salt = F.l1_loss(masked_pred, teacher_goals[indices])
                # LR-JEPA uses stopped-gradient next states and same-batch negatives.
                energy = torch.cdist(prediction, student_goals.detach()) / math.sqrt(width)
                positive = energy.diagonal()
                labels = train_skills[indices]
                negatives = labels[:, None] != labels[None, :]
                margins = F.relu(0.20 + positive[:, None] - energy) * negatives
                loss = salt + positive.mean() + margins.sum() / negatives.sum().clamp_min(1)
                if strength:
                    loss = loss + strength * sigreg(state, projection_rng)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([*student.parameters(), *predictor.parameters()], 1.0,
                                         error_if_nonfinite=True)
                optimizer.step()

        student.eval()
        with torch.no_grad():
            train_z = embed(student, train_state_batches)
            eval_z = embed(student, eval_state_batches)
            goal_prototypes = prototypes(embed(student, train_goal_batches))
            predictions = predictor(torch.cat((embed(student, eval_prior_batches), eval_actions), dim=1))
            similarities = -torch.cdist(predictions, goal_prototypes)
        metrics, scores, hits, probe = evaluate(train_z, eval_z, similarities)
        metrics["bootstrap_vs_frozen_baseline"] = bootstrap(scores, hits)
        shuffled = similarities[:, permutation]
        ranks = _retrieval_ranks(shuffled.tolist(), targets)
        control_recall = _mean_metric(None, [int(rank == 1) for rank in ranks])
        matched_energy = -similarities[query_indices, targets].mean().item()
        shuffled_energy = -shuffled[query_indices, targets].mean().item()
        gain = metrics["bootstrap_vs_frozen_baseline"]["escalation_auroc"]
        row = {
            **metrics,
            "lambda": strength,
            "auroc": metrics["escalation_auroc"],
            "auroc_delta": gain["delta_observed"],
            "auroc_ci95_low": gain["ci95_low"],
            "erank_ratio": metrics["effective_rank"]["erank_ratio"],
            "collapsed": metrics["effective_rank"]["collapsed"],
            "shuffled_goal_degrades": (
                control_recall < metrics["recall_at_1"] and shuffled_energy > matched_energy
            ),
            "shuffled_goal_control": {
                "recall_at_1": control_recall,
                "mrr": _mean_metric(None, [1 / rank for rank in ranks]),
                "matched_goal_mean_energy": matched_energy,
                "shuffled_goal_mean_energy": shuffled_energy,
            },
        }
        sweep_rows.append(row)
        verdict = select_pareto_verdict(
            sweep_rows, min_auroc_gain=config["min_auroc_gain"],
            min_erank_ratio=config["min_erank_ratio"])
        if verdict["best_lambda"] == strength:
            torch.save({
                "base_model": MODEL,
                "base_revision": revision,
                "lambda": strength,
                "student": {name: p.detach().cpu().half() for name, p in student.named_parameters()
                            if p.requires_grad},
                "predictor": {name: p.detach().cpu().half() for name, p in predictor.state_dict().items()},
                "linear_probe": {name: p.detach().cpu() for name, p in probe.state_dict().items()},
                "goal_prototypes": goal_prototypes.cpu().half(),
                "skills": skills,
                "max_length": 256,
            }, directory / STAGED_CHECKPOINT)
        del student, predictor, optimizer

    after = _teacher_checksum(teacher)
    receipt = {
        "pilot": pilot,
        "frozen_split": FROZEN_SPLIT,
        "config": config,
        "teacher": MODEL,
        "teacher_revision": revision,
        "teacher_sha_before": before,
        "teacher_sha_after": after,
        "gpu": torch.cuda.get_device_name(device),
        "compute_dtype": "bf16" if use_bf16 else "fp32",
        "epochs": epochs,
        "batch_size": batch_size,
        "train_count": len(train),
        "heldout_count": len(heldout),
        "heldout_escalation_count": len(eval_labels),
        "heldout_retrieval_count": len(targets),
        "heldout_skills_missing_from_goal_bank": unseen,
        "overlap_report": overlap,
        "frozen_baseline": baseline,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "sweep_rows": sweep_rows,
        **verdict,
    }
    if before == after and verdict["decision"] == "UNIFIED_PARETO_CHECKPOINT":
        (directory / STAGED_CHECKPOINT).replace(directory / checkpoint_name)
    (directory / receipt_name).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def _run_colab(args):
    decade = args.preset == "decade"
    config = DECADE_CONFIG if decade else DEFAULT_CONFIG
    lambdas = DECADE_LAMBDAS if decade else LAMBDAS
    pilot = DECADE_PILOT if decade else PILOT
    checkpoint_name = DECADE_CHECKPOINT if decade else CHECKPOINT
    receipt_name = DECADE_RECEIPT if decade else RECEIPT
    started = time.monotonic()
    stop = threading.Event()
    run_limit = min(WALL_SECONDS, config["budget_cap_cu"] * 3600 / args.cu_per_hour)

    def heartbeat():
        while not stop.wait(20):
            print(f"{pilot} heartbeat elapsed={time.monotonic() - started:.0f}s", flush=True)

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    old_term = signal.signal(signal.SIGTERM, interrupted)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="jepa-sigreg-") as directory_name:
            directory = Path(directory_name)
            receipt_path = directory / receipt_name
            worker = None
            receipt = {"pilot": pilot, "frozen_split": FROZEN_SPLIT, "config": config}
            exit_code = 1
            try:
                worker = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", directory_name,
                     "--bundle", str(args.bundle),
                     "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                     "--preset", args.preset],
                    start_new_session=True,
                )
                remaining = run_limit - PACK_RESERVE_SECONDS - (time.monotonic() - started)
                if worker.wait(timeout=max(0.0, remaining)):
                    raise RuntimeError(f"GPU worker exited with status {worker.returncode}")
                receipt = json.loads(receipt_path.read_text())
                if receipt["teacher_sha_before"] != receipt["teacher_sha_after"]:
                    raise RuntimeError("Frozen teacher checksum changed")
                if tuple(row["lambda"] for row in receipt["sweep_rows"]) != lambdas:
                    raise RuntimeError("Worker did not complete all sweep arms")
                if receipt["decision"] == "UNIFIED_PARETO_CHECKPOINT" and not (
                    directory / checkpoint_name
                ).is_file():
                    raise RuntimeError("Selected checkpoint is missing")
                exit_code = 0
            except subprocess.TimeoutExpired:
                receipt["error"] = "GPU worker reached the wall-clock or estimated CU deadline"
            except KeyboardInterrupt:
                receipt["error"] = "GPU worker interrupted"
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                receipt["error"] = str(exc)
            finally:
                if worker is not None and worker.poll() is None:
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    worker.wait()
                elapsed = time.monotonic() - started
                receipt["wall_seconds"] = elapsed
                checkpoint = directory / checkpoint_name
                receipt["estimated_cu"] = elapsed * args.cu_per_hour / 3600
                receipt["cu_per_hour_assumption"] = args.cu_per_hour
                if elapsed >= run_limit:
                    receipt["error"] = "Sweep reached the wall-clock or estimated CU deadline"
                    exit_code = 1
                if exit_code:
                    receipt.update(decision="RUN_FAILED", best_lambda=None)
                decision = receipt["decision"]
                receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
                # Store alongside the final path so replacement is atomic even across mounts.
                with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as archive_file:
                    archive_path = Path(archive_file.name)
                try:
                    with tarfile.open(archive_path, "w:gz", compresslevel=1) as archive:
                        archive.add(receipt_path, arcname=receipt_name)
                        if decision == "UNIFIED_PARETO_CHECKPOINT":
                            archive.add(checkpoint, arcname=checkpoint_name)
                    os.replace(archive_path, args.output)
                finally:
                    archive_path.unlink(missing_ok=True)
                print(f"{pilot} {decision} {args.output}", flush=True)
            return exit_code
    finally:
        stop.set()
        thread.join()
        signal.signal(signal.SIGTERM, old_term)


def main(argv=None):
    parser = argparse.ArgumentParser(description=PILOT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--colab-run", action="store_true", help="Run the CUDA sweep")
    modes.add_argument("--plan", action="store_true", help="Print the experiment plan as JSON")
    modes.add_argument("--dry-run", action="store_true", help="Print the plan without loading data or GPU libraries")
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=DEFAULT_CU_PER_HOUR,
                        help="Estimated runtime billing rate in Colab compute units per hour")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--preset", choices=("baseline", "decade"),
                        default=os.environ.get("COLAB_SWEEP_PRESET", "baseline"))
    validate_sweep_config(DEFAULT_CONFIG)
    validate_sweep_config(DECADE_CONFIG, DECADE_LAMBDAS, 0.07)
    raw_args = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(raw_args)
    if args.output is None:
        args.output = DECADE_OUTPUT if args.preset == "decade" else OUTPUT
    if not math.isfinite(args.cu_per_hour) or args.cu_per_hour <= 0:
        parser.error("Use a positive finite CU rate")
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Use positive epochs and a batch size of at least two")
    if args.worker is not None:
        _gpu_worker(args.bundle, args.worker, args.epochs, args.batch_size, args.preset)
    elif args.colab_run or (not raw_args and args.bundle.is_file()):
        return _run_colab(args)
    else:
        print(json.dumps({
            "pilot": DECADE_PILOT if args.preset == "decade" else PILOT,
            "mode": "dry-run" if args.dry_run else "plan",
            "model": MODEL,
            "frozen_split": FROZEN_SPLIT,
            **(DECADE_CONFIG if args.preset == "decade" else DEFAULT_CONFIG),
            "baseline": "frozen_baseline",
            "control": "shuffled_goal_control",
            "inputs": INPUTS,
            "bundle": str(args.bundle),
            "output": str(args.output if args.output != OUTPUT else (
                DECADE_OUTPUT if args.preset == "decade" else OUTPUT)),
            "receipt": DECADE_RECEIPT if args.preset == "decade" else RECEIPT,
            "checkpoint": DECADE_CHECKPOINT if args.preset == "decade" else CHECKPOINT,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "wall_cap_seconds": WALL_SECONDS,
            "cu_per_hour_assumption": args.cu_per_hour,
            "estimated_budget_seconds": (DECADE_CONFIG if args.preset == "decade" else DEFAULT_CONFIG)["budget_cap_cu"] * 3600 / args.cu_per_hour,
            "max_overlap_exclusive": OVERLAP_LIMIT,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
