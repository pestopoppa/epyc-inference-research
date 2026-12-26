"""Standalone Colab runner and standard-library metrics for the JEPA state pilot."""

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

PILOT = "COLAB-JEPA-PILOT-A-SWM-ENCODER-1"
MODEL = "BAAI/bge-base-en-v1.5"
BUNDLE = Path("/content/jepa_a_bundle.tar.gz")
OUTPUT = Path("/content/w7_t3_jepa_a_out.tar.gz")
RECEIPT = "JEPA-PILOT-A-SWM-1.json"
CHECKPOINT = "student_ranker.pt"
INPUTS = (
    "dm_counterfactual_v3_dropin_train.jsonl",
    "dm_counterfactual_v3_dropin_val.jsonl",
    "gate_shadow_knowline.jsonl",
)
ARMS = ("frozen_baseline", "salt_unreg", "salt_sigreg", "shuffled_goal_control")
WALL_SECONDS = 3600
PACK_RESERVE_SECONDS = 60
GPU_HOURS_CAP = 6.0
OVERLAP_LIMIT = 0.02
GAIN_FLOOR = 0.03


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


def compute_recall_at_k(sim_matrix, k=1):
    """Recall with one relevant item per query at the diagonal position."""
    if k < 1:
        raise ValueError("k must be positive")
    ranks = _retrieval_ranks(sim_matrix, range(len(sim_matrix)))
    return sum(rank <= k for rank in ranks) / len(ranks)


def _percentile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def paired_bootstrap_delta(y_true, scores_base, scores_cand, metric_fn, n_resamples=1000, seed=42):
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
        "clears_3pp_floor": mean >= GAIN_FLOOR and low > 0,
    }


def _jacobi_eigenvalues(gram):
    """Cyclic Jacobi sweeps for a small symmetric positive semidefinite matrix."""
    size = len(gram)
    tolerance = max(gram[i][i] for i in range(size)) * 1e-12
    for _ in range(50):
        changed = False
        for i in range(size):
            for j in range(i + 1, size):
                cross = gram[i][j]
                if abs(cross) <= tolerance:
                    continue
                changed = True
                tau = (gram[j][j] - gram[i][i]) / (2 * cross)
                tangent = math.copysign(1, tau) / (abs(tau) + math.hypot(1, tau))
                cosine = 1 / math.hypot(1, tangent)
                sine = tangent * cosine
                gram[i][i] -= tangent * cross
                gram[j][j] += tangent * cross
                gram[i][j] = gram[j][i] = 0.0
                for k in range(size):
                    if k != i and k != j:
                        left, right = gram[k][i], gram[k][j]
                        gram[k][i] = gram[i][k] = cosine * left - sine * right
                        gram[k][j] = gram[j][k] = sine * left + cosine * right
        if not changed:
            break
    return [max(0.0, gram[i][i]) for i in range(size)]


def compute_effective_rank_and_collapse(embeddings, min_erank_ratio=0.10, min_std=1e-3):
    """Use centered covariance eigenvalues and population feature standard deviations."""
    if type(embeddings).__module__.split(".")[0] == "torch":
        import torch

        if embeddings.ndim != 2 or not all(embeddings.shape):
            raise ValueError("Expected a nonempty embedding matrix")
        n, d = embeddings.shape
        centered = embeddings.detach().float()
        if not torch.isfinite(centered).all():
            raise ValueError("Embeddings must be finite")
        centered = centered - centered.mean(dim=0)
        stds = centered.square().mean(dim=0).sqrt().tolist()
        eigenvalues = torch.linalg.svdvals(centered).square().tolist()
    else:
        rows = [list(map(float, row)) for row in embeddings]
        n = len(rows)
        if not n or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("Expected a nonempty rectangular embedding matrix")
        if any(not math.isfinite(value) for row in rows for value in row):
            raise ValueError("Embeddings must be finite")
        d = len(rows[0])
        columns = [[value - math.fsum(col) / n for value in col] for col in zip(*rows)]
        stds = [math.sqrt(math.fsum(value * value for value in col) / n) for col in columns]
        samples = list(zip(*columns)) if n <= d else columns
        gram = [[math.fsum(a * b for a, b in zip(left, right)) for right in samples]
                for left in samples]
        eigenvalues = _jacobi_eigenvalues(gram)
    mass = math.fsum(eigenvalues)
    probabilities = [value / mass for value in eigenvalues if value > 0]
    erank = math.exp(-math.fsum(p * math.log(p) for p in probabilities)) if mass else 0.0
    ratio = erank / min(n, d)
    mean_std = math.fsum(stds) / d
    return {"effective_rank": erank, "erank_ratio": ratio, "mean_std": mean_std,
            "min_std": min(stds), "collapsed": ratio < min_erank_ratio or mean_std < min_std}


def _sigreg_grid():
    # The integrand is even. Integrate the positive half with Gaussian weighting.
    frequencies = [i / 10 for i in range(1, 41)]
    normal_cf = [math.exp(-t * t / 2) for t in frequencies]
    weights = [0.2 * value for value in normal_cf]
    weights[-1] *= 0.5
    return frequencies, normal_cf, weights


def sigreg_epps_pulley_penalty_stdlib(z_1d_samples):
    """Integrate the squared empirical vs N(0, 1) characteristic function gap."""
    samples = list(z_1d_samples)
    if not samples or not all(map(math.isfinite, samples)):
        raise ValueError("SIGReg requires finite samples")
    frequencies, normal_cf, weights = _sigreg_grid()
    return math.fsum(
        weight * ((math.fsum(math.cos(t * z) for z in samples) / len(samples) - target) ** 2
                  + (math.fsum(math.sin(t * z) for z in samples) / len(samples)) ** 2)
        for t, target, weight in zip(frequencies, normal_cf, weights)
    )


def evaluate_jepa_pilot_a_gate(receipt):
    """Gate the prespecified SALT+SIGReg candidate using its bootstrap vs frozen BGE."""
    budget = receipt.get("g4_hours", math.inf)
    overlap = receipt.get("overlap_report", {}).get("max_kept_overlap", math.inf)
    checksum = receipt.get("teacher_sha_before")
    gains = receipt.get("bootstrap_vs_frozen_baseline", {})

    def clears(metric):
        result = gains.get(metric, {})
        mean = result.get("delta_mean", -math.inf)
        low = result.get("ci95_low", -math.inf)
        return math.isfinite(mean) and math.isfinite(low) and mean >= GAIN_FLOOR and low > 0

    passed = (
        0 <= budget <= GPU_HOURS_CAP
        and 0 <= overlap < OVERLAP_LIMIT
        and bool(checksum) and checksum == receipt.get("teacher_sha_after")
        and receipt.get("effective_rank", {}).get("collapsed") is False
        and receipt.get("shuffled_goal_degrades", True) is True
        and (clears("escalation_auroc") or clears("recall_at_1"))
    )
    return "GO_PROMOTE" if passed else "STOP_NO_PROMOTE"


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


def _gpu_worker(bundle, directory, started, epochs, batch_size):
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
    teacher = AutoModel.from_pretrained(MODEL).float().to(device).requires_grad_(False).eval()
    revision = teacher.config._commit_hash
    if not revision:
        raise RuntimeError("Could not resolve a reproducible BGE revision")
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

    train_states = embed(teacher, tensor_batches(train, "state"))
    eval_states = embed(teacher, eval_state_batches)
    train_actions = embed(teacher, tensor_batches(train, "action"))
    eval_actions = embed(teacher, eval_action_batches)
    teacher_goals = embed(teacher, tensor_batches(train, "goal"))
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
            "effective_rank": compute_effective_rank_and_collapse(states_eval),
        }
        return metrics, scores, hits, probe

    baseline, base_scores, base_hits, _ = evaluate(
        train_states, eval_states,
        F.normalize(embed(teacher, eval_prior_batches)) @ F.normalize(prototypes(teacher_goals)).T,
    )
    arms = {"frozen_baseline": baseline}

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
    for arm in ARMS[1:3]:
        print(f"{PILOT} training {arm}", flush=True)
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
                if arm == "salt_sigreg":
                    loss = loss + sigreg(state, projection_rng)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([*student.parameters(), *predictor.parameters()], 1.0,
                                         error_if_nonfinite=True)
                optimizer.step()

        student.eval()
        with torch.no_grad():
            train_z = embed(student, tensor_batches(train, "state"))
            eval_z = embed(student, eval_state_batches)
            goal_prototypes = prototypes(embed(student, tensor_batches(train, "goal")))
            predictions = predictor(torch.cat((embed(student, eval_prior_batches), eval_actions), dim=1))
            similarities = -torch.cdist(predictions, goal_prototypes)
        metrics, scores, hits, probe = evaluate(train_z, eval_z, similarities)
        metrics["bootstrap_vs_frozen_baseline"] = bootstrap(scores, hits)
        arms[arm] = metrics
        if arm == "salt_unreg":
            del student, predictor, optimizer
            continue

        # Keep queries, scores, and the goal bank fixed. Derange skill-to-goal
        # assignments so the control isolates sensitivity to target correspondence.
        skill_order = list(range(len(skills)))
        random.Random(713).shuffle(skill_order)
        permutation = list(range(len(skills)))
        for original, wrong in zip(skill_order, skill_order[1:] + skill_order[:1]):
            permutation[original] = wrong
        shuffled = similarities[:, permutation]
        ranks = _retrieval_ranks(shuffled.tolist(), targets)
        control_hits = [int(rank == 1) for rank in ranks]
        control_recall = _mean_metric(None, control_hits)
        rows = list(range(len(targets)))
        matched_energy = -similarities[rows, targets].mean().item()
        shuffled_energy = -shuffled[rows, targets].mean().item()
        arms["shuffled_goal_control"] = {
            **metrics,
            "recall_at_1": control_recall,
            "mrr": _mean_metric(None, [1 / rank for rank in ranks]),
            "matched_goal_mean_energy": matched_energy,
            "shuffled_goal_mean_energy": shuffled_energy,
            "bootstrap_vs_frozen_baseline": bootstrap(scores, control_hits),
        }

    after = _teacher_checksum(teacher)
    receipt = {
        "pilot": PILOT,
        "teacher": MODEL,
        "teacher_revision": revision,
        "teacher_sha_before": before,
        "teacher_sha_after": after,
        "encoder_parameters": sum(parameter.numel() for parameter in teacher.parameters()),
        "gpu": torch.cuda.get_device_name(device),
        "compute_dtype": "bf16" if use_bf16 else "fp32",
        "epochs": epochs,
        "batch_size": batch_size,
        "train_count": len(train),
        "heldout_count": len(heldout),
        "heldout_escalation_count": len(eval_labels),
        "retrieval_skills": skills,
        "heldout_retrieval_count": len(targets),
        "heldout_skills_missing_from_goal_bank": unseen,
        "overlap_report": overlap,
        "candidate": "salt_sigreg",
        "effective_rank": metrics["effective_rank"],
        "bootstrap_vs_frozen_baseline": metrics["bootstrap_vs_frozen_baseline"],
        "shuffled_goal_degrades": control_recall < metrics["recall_at_1"] and shuffled_energy > matched_energy,
        "arms": arms,
        "g4_hours": (time.monotonic() - started) / 3600,
    }
    receipt["decision"] = evaluate_jepa_pilot_a_gate(receipt)
    if receipt["decision"] == "GO_PROMOTE":
        torch.save({
            "base_model": MODEL,
            "base_revision": revision,
            "student": {name: p.detach().cpu().half() for name, p in student.named_parameters()
                        if p.requires_grad},
            "predictor": {name: p.detach().cpu().half() for name, p in predictor.state_dict().items()},
            "linear_probe": {name: p.detach().cpu() for name, p in probe.state_dict().items()},
            "goal_prototypes": goal_prototypes.cpu().half(),
            "skills": skills,
            "max_length": 256,
        }, directory / CHECKPOINT)
    (directory / RECEIPT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def _run_colab(args):
    started = time.monotonic()
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(20):
            print(f"{PILOT} heartbeat elapsed={time.monotonic() - started:.0f}s", flush=True)

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    old_term = signal.signal(signal.SIGTERM, interrupted)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="jepa-pilot-") as directory_name:
            directory = Path(directory_name)
            receipt_path = directory / RECEIPT
            worker = None
            receipt = {"pilot": PILOT}
            exit_code = 1
            try:
                worker = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", directory_name,
                     "--bundle", str(args.bundle), "--started", str(started),
                     "--epochs", str(args.epochs), "--batch-size", str(args.batch_size)],
                    start_new_session=True,
                )
                remaining = WALL_SECONDS - PACK_RESERVE_SECONDS - (time.monotonic() - started)
                if worker.wait(timeout=max(0.0, remaining)):
                    raise RuntimeError(f"GPU worker exited with status {worker.returncode}")
                receipt = json.loads(receipt_path.read_text())
                exit_code = 0
            except subprocess.TimeoutExpired:
                receipt["error"] = "GPU worker reached the wall-clock deadline"
            except KeyboardInterrupt:
                receipt["error"] = "GPU worker interrupted"
            except (OSError, RuntimeError, ValueError) as exc:
                receipt["error"] = str(exc)
            finally:
                if worker is not None and worker.poll() is None:
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    worker.wait()
                elapsed = time.monotonic() - started
                receipt.update(wall_seconds=elapsed, g4_hours=elapsed / 3600)
                checkpoint = directory / CHECKPOINT
                decision = evaluate_jepa_pilot_a_gate(receipt)
                if elapsed >= WALL_SECONDS or exit_code or not checkpoint.is_file():
                    decision = "STOP_NO_PROMOTE"
                receipt["decision"] = decision
                receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
                # Store alongside the final path so replacement is atomic even across mounts.
                with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as archive_file:
                    archive_path = Path(archive_file.name)
                try:
                    with tarfile.open(archive_path, "w:gz", compresslevel=1) as archive:
                        archive.add(receipt_path, arcname=RECEIPT)
                        if decision == "GO_PROMOTE":
                            archive.add(checkpoint, arcname=CHECKPOINT)
                    os.replace(archive_path, args.output)
                finally:
                    archive_path.unlink(missing_ok=True)
                print(f"{PILOT} {decision} {args.output}", flush=True)
            return exit_code
    finally:
        stop.set()
        thread.join()
        signal.signal(signal.SIGTERM, old_term)


def main(argv=None):
    parser = argparse.ArgumentParser(description=PILOT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--colab-run", action="store_true", help="Run the CUDA pilot")
    modes.add_argument("--plan", action="store_true", help="Print the experiment plan as JSON")
    modes.add_argument("--dry-run", action="store_true", help="Print the plan without loading data or GPU libraries")
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    raw_args = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(raw_args)
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Use positive epochs and a batch size of at least two")
    if args.worker is not None:
        _gpu_worker(args.bundle, args.worker, args.started, args.epochs, args.batch_size)
    elif args.colab_run or (not raw_args and args.bundle.is_file()):
        return _run_colab(args)
    else:
        print(json.dumps({
            "pilot": PILOT,
            "mode": "dry-run" if args.dry_run else "plan",
            "model": MODEL,
            "arms": ARMS,
            "candidate": "salt_sigreg",
            "inputs": INPUTS,
            "bundle": str(args.bundle),
            "output": str(args.output),
            "receipt": RECEIPT,
            "checkpoint": CHECKPOINT,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "wall_cap_seconds": WALL_SECONDS,
            "g4_hours_cap": GPU_HOURS_CAP,
            "max_overlap_exclusive": OVERLAP_LIMIT,
            "bootstrap_resamples": 1000,
            "gain_floor": GAIN_FLOOR,
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
