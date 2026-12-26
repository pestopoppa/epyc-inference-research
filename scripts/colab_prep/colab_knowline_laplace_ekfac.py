#!/usr/bin/env python3
"""Run the KnowLine K-FAC Laplace and EK-FAC experiment in a standalone Colab job."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "PelaAI/KnowLine-4B-Gen5.5"
JOB = "COLAB-KNOWLINE-LAPLACE-EKFAC-1"
BUNDLE = Path("/content/knowline_bundle.tar.gz")
OUTPUT = Path("/content/w7_t2_knowline_out.tar.gz")
WALL_SECONDS = 2400
OPTION_IDS = (32, 33, 34, 35)
ROUTE = ("pre_routing", "route_tier")
FEATURE_COUNT = 32
DAMPING = 0.01
KFAC_RANK = 16
INCUMBENT_T = 1.50
INCUMBENT_ECE = 0.1050
LATENCY_MS = 31.5

# Keep the native v3 protocol inline so _s4_remote_job.py can run by itself.
_NATIVE_INSTRUCTIONS = """\
Answer the numbered questions below. Each block ends with its own
"Answer (one of: ...):" cue. The decoder writes each question, in order, as
"Q <id>: <question text>" followed by that cue, and allows EXACTLY ONE answer
token at each cue; the token must be one of the block's declared candidates.
Answer every question with one of its declared candidates, in question order.
Emit nothing else: no separators, prose, punctuation or explanation."""
QUESTIONS = {
    "ingress": (
        (
            "route_tier",
            "Which reasoning tier best fits the request's actual work? Use simple_worker "
            "for routine tasks, hard_code_math for non-trivial coding/debugging, and "
            "architect_consult for deep quantitative/scientific derivation or complex "
            "architectural reasoning. Respect confident coder_escalation/architect_general "
            "memrl_priors, but select hard_code_math or architect_consult whenever task "
            "semantics clearly require them even if historical priors defaulted to "
            "frontdoor. Q and similarity are not win probabilities. Use uncertain only "
            "when genuinely ambiguous between tiers or insufficiently confident.",
            ("simple_worker", "hard_code_math", "architect_consult", "uncertain"),
            (
                "Direct factual lookup, short QA, translation, summarization, formatting, "
                "document extraction, or straightforward single-step tool/file operations "
                "handled fast by frontdoor.",
                "Writing, debugging, refactoring, tracing, or optimizing non-trivial code, "
                "algorithmic programming, data structures, or software engineering tasks "
                "suited for coder_escalation.",
                "Deep multi-step mathematical derivations or proofs, competition-level math, "
                "graduate-level physics/chemistry/biology/quantitative science, formal "
                "logic/combinatorics, or complex multi-constraint architectural reasoning "
                "suited for architect_general.",
                "Genuinely ambiguous between tiers or insufficient confidence; escalate "
                "for second opinion.",
            ),
        ),
        (
            "thinking_tier",
            "What reasoning depth does the request need before emitting the final answer?",
            ("none", "concise", "deep"),
            (
                "Direct lookup, formatting, or simple QA; no reasoning needed.",
                "Moderate reasoning, multiple-choice analysis, or standard coding/debugging.",
                "Hard multi-step mathematical/scientific derivation, proof, or complex "
                "algorithmic design.",
            ),
        ),
    ),
    "post_frontdoor": (
        (
            "decision",
            "Given the request, frontdoor candidate answer, and confidence signals, "
            "should the answer be accepted or escalated to a stronger model?",
            ("accept", "escalate"),
            (
                "Candidate answer is correct and complete; return it directly.",
                "Candidate answer is likely wrong, incomplete, or uncertain; escalate.",
            ),
        ),
    ),
    "phase_a": (
        (
            "decision",
            "Should the architect solve this request directly or delegate execution to a specialist?",
            ("direct", "delegate"),
            (
                "Architect answers directly without specialist delegation.",
                "Architect delegates bounded implementation or calculation to a specialist.",
            ),
        ),
    ),
    "post_specialist": (
        (
            "decision",
            "Given the request and specialist candidate answer, should the answer be "
            "finalized or sent back for reinvestigation?",
            ("finalize", "reinvestigate"),
            (
                "Specialist answer is correct and ready to finalize.",
                "Specialist answer has errors or gaps and should be reinvestigated.",
            ),
        ),
    ),
}
_CONTROL_PATTERN = re.compile(
    r'<(?=[|｜][\w:.\-/▁"]{1,64}[|｜]?>)|<(?=[\w\-]{1,32}[|｜]>)'
    r'|<(?=/?s>)|<(?=(?:start|end)_of_turn>)|<(?=(?:bos|eos|pad|unk|mask)>)'
    r'|<(?=[|｜]DSML[|｜])|<(?=/?dsml:)|<(?=SPECIAL_\d{1,5}>)|<(?=tts_[a-z_]{1,24}>)'
    r'|\[(?=/?(?:CLS|SEP|MASK|PAD|UNK|INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS|IMG|IMG_BREAK|IMG_END)\])',
    re.ASCII,
)


V3_QUESTIONS = {
    "pre_routing": QUESTIONS["ingress"],
    "post_frontdoor": QUESTIONS["post_frontdoor"],
    "post_specialist": QUESTIONS["post_specialist"],
    "fast_worker_gate": (
        ("decision", "Should this request be routed to worker_fast?",
         ("yes", "no"),
         ("Use worker_fast for this request.", "Continue through the standard routing path.")),
    ),
}


def render_native_knowline_example(edge, features, labels, max_state_chars: int = 1800, questions=None):
    state = json.dumps({k: v for k, v in features.items() if v is not None}, sort_keys=True,
                       ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(state) > max_state_chars:
        half = max_state_chars // 2 - 8
        state = state[:half] + " ... " + state[-half:]
    state = _CONTROL_PATTERN.sub(lambda m: m.group(0) + "\u200b", state)
    lines = [_NATIVE_INSTRUCTIONS, "", f"STATE:\n{state}", "", "QUESTION SEQUENCE:"]
    pairs = []
    question_bank = QUESTIONS if questions is None else questions
    for index, item in enumerate(question_bank[edge], 1):
        qid, question, options = item[0], item[1], item[2]
        descriptions = item[3] if len(item) > 3 else ()
        keys = "ABCD"[:len(options)]
        lines.extend([f"{index}. id={qid} kind=choice", f"   question: {question}",
                      "   candidates: " + " | ".join(f"{k} = {v}" for k, v in zip(keys, options))])
        for label, desc in zip(options, descriptions):
            if desc:
                lines.append(f"   candidate description [{label}]: {desc}")
        lines.append(f"   Answer with the key (one of: {', '.join(keys)}):")
        try:
            key = keys[options.index(labels[qid])]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid label for {edge}/{qid}") from exc
        pairs.append((f"\n{qid}: ", key))
    return "\n".join(lines) + "\n", pairs


def validate_laplace_config(cfg):
    mode = cfg["curvature_mode"]
    if mode == "diagonal_fisher":
        raise ValueError("diagonal_fisher is forbidden")
    if mode not in ("kfac_lowrank", "ekfac"):
        raise ValueError(f"Unsupported curvature mode: {mode}")
    if not 0 < cfg["budget_cap_g4_hours"] <= 1:
        raise ValueError("Budget must be positive and at most one G4-hour")
    if cfg["latency_gate_ms"] != LATENCY_MS or cfg["incumbent_ece"] != INCUMBENT_ECE:
        raise ValueError("Expected fixed 31.5 ms latency and 0.1050 ECE gates")


def softmax(logits):
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def compute_ece_and_nll(probs_list, labels, n_bins=15):
    """Use equal-width confidence bins and macro-F1 over the declared options."""
    if not probs_list or len(probs_list) != len(labels) or n_bins < 1:
        raise ValueError("Expected aligned nonempty probabilities and labels and positive bins")
    size = len(labels)
    classes = len(probs_list[0])
    bins = [0.0] * n_bins
    actual, predicted, true_positive = Counter(labels), Counter(), Counter()
    nll = 0.0
    for probs, label in zip(probs_list, labels):
        if (len(probs) != classes or not 0 <= label < classes
                or any(not 0 <= p <= 1 for p in probs) or not math.isclose(sum(probs), 1, abs_tol=1e-6)):
            raise ValueError("Invalid probability row or label")
        best = max(range(classes), key=probs.__getitem__)
        confidence = probs[best]
        correct = best == label
        bins[min(int(confidence * n_bins), n_bins - 1)] += correct - confidence
        predicted[best] += 1
        true_positive[best] += correct
        nll -= math.log(max(probs[label], 1e-300))
    f1 = [2 * true_positive[i] / max(1, actual[i] + predicted[i]) for i in range(classes)]
    return {"ece": sum(map(abs, bins)) / size, "nll": nll / size,
            "accuracy": true_positive.total() / size, "macro_f1": sum(f1) / classes}


def _cholesky(cov):
    n = len(cov)
    if any(len(row) != n or any(not math.isfinite(x) for x in row) for row in cov):
        raise ValueError("Expected a finite square covariance")
    tolerance = 1e-10 * max(1.0, *(abs(cov[i][i]) for i in range(n)))
    lower = [[0.0] * n for _ in cov]
    for i in range(n):
        for j in range(i + 1):
            if abs(cov[i][j] - cov[j][i]) > tolerance:
                raise ValueError("Covariance must be symmetric")
            value = cov[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j and value >= -tolerance:
                lower[i][j] = math.sqrt(max(0.0, value))
            elif i != j and lower[j][j]:
                lower[i][j] = value / lower[j][j]
            elif abs(value) > tolerance:
                raise ValueError("Covariance must be positive semidefinite")
    return lower


def mc_softmax_probit_predict(mu_logits, cov_matrix, n_samples=256, seed=42):
    """Return MC predictive probabilities and the multiclass probit approximation."""
    n = len(mu_logits)
    if not n or n != len(cov_matrix) or n_samples < 1 or any(
        not math.isfinite(x) for x in mu_logits
    ):
        raise ValueError("Expected aligned finite logits, covariance and positive sample count")
    lower = _cholesky(cov_matrix)
    rng = random.Random(seed)
    sums = [0.0] * n
    for _ in range(n_samples):
        noise = [rng.gauss(0, 1) for _ in range(n)]
        draw = [mu + sum(lower[i][j] * noise[j] for j in range(i + 1))
                for i, mu in enumerate(mu_logits)]
        for i, probability in enumerate(softmax(draw)):
            sums[i] += probability
    probit = softmax([mu / math.sqrt(1 + math.pi / 8 * max(0, cov_matrix[i][i]))
                      for i, mu in enumerate(mu_logits)])
    return {"mc": [total / n_samples for total in sums], "probit": probit}


def _ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for i in ordered[start:end]:
            ranks[i] = (start + end - 1) / 2
        start = end
    return ranks


def _spearman(left, right):
    left_ranks, right_ranks = _ranks(left), _ranks(right)
    if left_ranks == right_ranks:
        return 1.0
    if len(set(left_ranks)) == 1 or len(set(right_ranks)) == 1:
        return None
    return statistics.correlation(left_ranks, right_ranks)


def ekfac_influence_scores(train_grads, val_grad, kfac_eigs, damping=1e-2, *, reference_scores=None):
    """Use gradients rotated into the K-FAC eigenbasis and EK-FAC second moments.

    Positive scores predict increased calibration loss on training upweighting.
    Without independent reference scores, check signs against ordinary K-FAC.
    """
    if (not train_grads or not val_grad or not 0 < damping < math.inf
            or len(val_grad) != len(kfac_eigs)
            or any(len(row) != len(val_grad) for row in train_grads)
            or any(not 0 <= value < math.inf for value in kfac_eigs)):
        raise ValueError("Invalid EK-FAC gradients, eigenvalues or damping")
    corrected = [sum(x * x for x in col) / len(train_grads) for col in zip(*train_grads)]

    def score(eigs, penalty):
        weighted = [v / (eig + penalty) for v, eig in zip(val_grad, eigs)]
        return [-sum(g * w for g, w in zip(row, weighted)) for row in train_grads]

    by_damping = {key: score(corrected, penalty) for key, penalty in
                  (("lambda/3", damping / 3), ("lambda", damping), ("3*lambda", 3 * damping))}
    central = by_damping["lambda"]
    worst = sorted(range(len(central)), key=lambda i: -central[i])
    top = [i for i in worst if central[i] > 0][:16]
    check = sorted(range(len(central)), key=lambda i: -abs(central[i]))[:16]
    reference = score(kfac_eigs, damping) if reference_scores is None else reference_scores
    if len(reference) != len(central):
        raise ValueError("Reference influence must align with training examples")

    def sign(value):
        return (value > 0) - (value < 0)

    agreed = sum(sign(central[i]) == sign(reference[i]) for i in check)
    return {"scores": central, "top_16": top, "scores_by_damping": by_damping,
            "sign_check": {"indices": check, "agreed": agreed, "n": len(check),
                           "agreement": agreed / len(check),
                           "reference": "kfac" if reference_scores is None else "empirical_full"},
            "spearman": {f"{a} vs {b}": _spearman(by_damping[a], by_damping[b])
                         for a, b in (("lambda/3", "lambda"), ("lambda", "3*lambda"),
                                      ("lambda/3", "3*lambda"))}}


def _scaled_softmax(logits, log_temperature):
    inverse = math.exp(-max(-4.0, min(4.0, log_temperature)))
    return softmax([value * inverse for value in logits])


def forward_only_predict(head, features, logits):
    """Apply a serialized head to the already computed last-token features."""
    log_t = head["bias"] + sum(weight * (value - mean) / scale
                               for weight, value, mean, scale in zip(
                                   head["weights"], features, head["mean"], head["scale"], strict=True))
    return _scaled_softmax(logits, log_t)


def fit_forward_only_temp_head(features, logits, target_probs, lr=0.05, steps=200):
    """Fit a standardized linear log-temperature model by teacher cross-entropy."""
    if (not features or len(features) != len(logits) or len(logits) != len(target_probs)
            or any(len(row) != len(features[0]) for row in features)
            or any(not row or len(row) != len(target) for row, target in zip(logits, target_probs))
            or not 0 < lr < math.inf or steps < 1):
        raise ValueError("Invalid or unaligned distillation data")
    means = [statistics.fmean(col) for col in zip(*features)]
    scales = [max(statistics.pstdev(col), 1e-6) for col in zip(*features)]
    normalized = [[1.0, *((x - m) / s for x, m, s in zip(row, means, scales))] for row in features]
    params = [0.0] * (len(means) + 1)
    first, second = params.copy(), params.copy()
    for step in range(1, steps + 1):
        grad = [0.0] * len(params)
        for row, values, target in zip(normalized, logits, target_probs):
            log_t = sum(x * w for x, w in zip(row, params))
            scale = math.exp(-max(-4.0, min(4.0, log_t)))
            probabilities = softmax([v * scale for v in values])
            slope = scale * sum(v * (q - p) for v, q, p in zip(values, target, probabilities))
            if (log_t < -4 and slope > 0) or (log_t > 4 and slope < 0):
                slope = 0.0
            for i, x in enumerate(row):
                grad[i] += slope * x / len(features)
        for i, g in enumerate(grad):
            first[i] = 0.9 * first[i] + 0.1 * g
            second[i] = 0.999 * second[i] + 0.001 * g * g
            params[i] -= lr * (first[i] / (1 - 0.9**step)) / (
                math.sqrt(second[i] / (1 - 0.999**step)) + 1e-8)
    return {"bias": params[0], "weights": params[1:], "mean": means, "scale": scales}


def evaluate_knowline_gate(receipt):
    """Evaluate the distilled head on final route-tier examples."""
    route = receipt["final_holdout"]["pre_routing/route_tier"]
    head, folded = route["forward_only"], route["folded_t_1_50"]
    latency = receipt["latency"]["estimated_serving_p50_ms"]
    delta = head["accuracy"] - folded["accuracy"]
    checks = {"matched_ece": 0 <= head["ece"] < folded["ece"],
              "historical_ece": 0 <= head["ece"] < INCUMBENT_ECE,
              "accuracy": delta >= -0.01 - 1e-12,
              "latency": latency is not None and 0 <= latency <= LATENCY_MS}
    return {"passed": all(checks.values()), "checks": checks, "accuracy_delta": delta}


def _cluster(row):
    # Specialist variants append a role to the question's task ID.
    return re.sub(r":(?:coder_escalation|architect_general)$", "", str(row["task_id"]))


def _validation_folds(rows, seed=42):
    groups = sorted({_cluster(row) for row in rows})
    random.Random(seed).shuffle(groups)
    if len(groups) < 2:
        raise ValueError("Need at least two validation task clusters")
    calibration = set(groups[:len(groups) // 2])
    return ([row for row in rows if _cluster(row) in calibration],
            [row for row in rows if _cluster(row) not in calibration])


def _stratified_sample(rows, count, seed=42):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["edge"], tuple(sorted(row["labels"].items())))].append(row)
    if not len(groups) <= count <= len(rows):
        raise ValueError("Cannot sample every stratum at requested size")
    rng = random.Random(seed)
    quotas = {key: count * len(group) / len(rows) for key, group in groups.items()}
    allocated = {key: max(1, int(quota)) for key, quota in quotas.items()}
    while sum(allocated.values()) < count:
        key = max((key for key in groups if allocated[key] < len(groups[key])),
                  key=lambda key: quotas[key] - allocated[key])
        allocated[key] += 1
    while sum(allocated.values()) > count:
        key = max((key for key in groups if allocated[key] > 1),
                  key=lambda key: allocated[key] - quotas[key])
        allocated[key] -= 1
    sample = [row for key, group in sorted(groups.items()) for row in rng.sample(group, allocated[key])]
    rng.shuffle(sample)
    return sample


def _encode_prompt(tokenizer, row):
    edge = row["edge"]
    for state_limit in (1800, 900, 450, 225):
        prefix, pairs = render_native_knowline_example(
            edge, row["features"], row["labels"], max_state_chars=state_limit,
            questions=V3_QUESTIONS)
        tokens = tokenizer.encode(prefix, add_special_tokens=False)
        cues = [(tokenizer.encode(cue, add_special_tokens=False), key) for cue, key in pairs]
        if len(tokens) + sum(len(cue) + 1 for cue, _ in cues) <= 2048:
            return tokens, cues
    raise ValueError(f"Native prompt exceeds 2048 tokens: {row['task_id']}")


def _collect(torch, model, tokenizer, target, rows, *, curvature):
    """Capture the exact option Jacobian wrt the final block LoRA-B output."""
    captured = {}

    def capture_adapter(_module, inputs, output):
        captured["activation"] = inputs[0][0, -1].detach().float()
        captured["adapter_output"] = output

    def capture_hidden(_module, inputs):
        captured["hidden"] = inputs[0][0, -1].detach()

    hooks = []
    if curvature:
        hooks = [target.register_forward_hook(capture_adapter),
                 model.get_output_embeddings().register_forward_pre_hook(capture_hidden)]
    results = []
    latencies = []
    try:
        for index, row in enumerate(rows):
            started = time.perf_counter()
            edge = row["edge"]
            tokens, cues = _encode_prompt(tokenizer, row)
            for (qid, _, options, _), (cue, gold_key) in zip(V3_QUESTIONS[edge], cues):
                tokens.extend(cue)
                candidate_ids = OPTION_IDS[:len(options)]
                inputs = torch.tensor([tokens], device=model.device)
                captured.clear()
                with torch.set_grad_enabled(curvature):
                    output = model(input_ids=inputs, use_cache=False, logits_to_keep=1)
                    scores = output.logits[0, -1, list(candidate_ids)].float()
                    item = {"family": (edge, qid), "task_id": row["task_id"], "row": index,
                            "label": ord(gold_key) - ord("A"), "logits": scores.detach().tolist()}
                    if curvature:
                        item["features"] = captured["hidden"][:FEATURE_COUNT].float().tolist()
                        adapter_output = captured["adapter_output"]
                        item["activation"] = captured["activation"]
                        item["output_jacobian"] = torch.stack([
                            torch.autograd.grad(score, adapter_output, retain_graph=i + 1 < len(scores)
                                                )[0][0, -1].float()
                            for i, score in enumerate(scores)])
                results.append(item)
                tokens.append(candidate_ids[max(range(len(options)), key=item["logits"].__getitem__)])
                del output, scores
            latencies.append((time.perf_counter() - started) * 1000)
    finally:
        for hook in hooks:
            hook.remove()
    return results, latencies


def _loss_gradient(torch, item):
    logits = item["activation"].new_tensor(item["logits"])
    residual = logits.softmax(0)
    residual[item["label"]] -= 1
    return (residual @ item["output_jacobian"]).outer(item["activation"])


def _ggn_rows(torch, item):
    # H = diag(p) - pp^T = R^T R for R = diag(sqrt(p))(I - 1 p^T).
    jac = item["output_jacobian"]
    p = jac.new_tensor(item["logits"]).softmax(0)
    return p.sqrt()[:, None] * (jac - p @ jac)


def _kfac_basis(torch, train):
    activations = torch.stack([item["activation"] for item in train])
    ggn = torch.cat([_ggn_rows(torch, item) for item in train])
    a_eigs, a_basis = torch.linalg.eigh(activations.T @ activations / len(train))
    # Solve the output factor through its smaller sample Gram matrix.
    s_eigs, sample_basis = torch.linalg.eigh(ggn @ ggn.T / len(train))
    s = s_eigs[-KFAC_RANK:]
    keep = s > s.max().clamp_min(0) * torch.finfo(s.dtype).eps * len(s_eigs)
    s = s[keep]
    basis = (ggn.T @ sample_basis[:, -KFAC_RANK:][:, keep]) / (len(train) * s).sqrt()
    return a_eigs.clamp_min(0), a_basis, s, basis


def _torch_posterior(torch, train, weight, basis):
    a, qa, s, qs = basis
    eigs = len(train) * s[:, None] * a[None, :]
    # Minimize the negative Laplace log evidence, up to constants common to all priors.
    priors = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    evidence = {prior: float(weight.square().sum() / (2 * prior)
                             + torch.log1p(prior * eigs).sum() / 2) for prior in priors}
    prior = min(evidence, key=evidence.get)

    def predict(item):
        j = item["output_jacobian"]
        x = item["activation"]
        # Woodbury in the Kronecker eigenbasis, keeping prior variance in the null space.
        projection = ((j @ qs)[:, :, None] * (x @ qa)[None, None, :]).flatten(1)
        shrinkage = (prior**2 * eigs / (1 + prior * eigs)).flatten()
        covariance = prior * x.square().sum() * (j @ j.T) - (projection * shrinkage) @ projection.T
        return item["logits"], covariance

    return predict, {"backend": "torch_last_block_kfac_woodbury", "prior_variance": prior,
                     "negative_evidence": evidence}


def _bayesian_posterior(torch, train, weight):
    from bayesian_lora import calculate_kronecker_factors, jacobian_mean, model_evidence, variance
    from bayesian_lora.main import cholesky_decompose_small_factors

    class LinearizedAdapter(torch.nn.Module):
        """Replay the actual LoRA-B weight with the captured local linearization."""

        def __init__(self):
            super().__init__()
            self.lora_B = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                                         device=weight.device)
            with torch.no_grad():
                self.lora_B.weight.copy_(weight)

        def forward(self, input_ids, output_jacobian, offset):
            return offset + (output_jacobian @ self.lora_B(input_ids).transpose(1, 2)).squeeze(-1)

    replay = LinearizedAdapter()

    def inputs(item):
        x = item["activation"][None, None, :]
        j = item["output_jacobian"][None]
        return {"input_ids": x, "output_jacobian": j,
                "offset": x.new_tensor(item["logits"])[None] - (j @ (x @ weight.T).mT).squeeze(-1)}

    batches = [inputs(item) for item in train]
    torch.manual_seed(42)
    factors = calculate_kronecker_factors(replay, lambda m, batch: m(**batch), batches,
                                          KFAC_RANK, 16, ["lora_B"])
    if set(factors) != {"lora_B"}:
        raise ValueError(f"Unexpected Bayesian LoRA factor names: {list(factors)}")
    a, s = factors["lora_B"]
    # The package averages the small activation factor and sums the large gradient factor.
    factors = cholesky_decompose_small_factors({"lora_B": (a, s)}, 16, weight.device, torch.float32)
    log_likelihood = -sum(compute_ece_and_nll([softmax(item["logits"])], [item["label"]])["nll"]
                          for item in train)
    evidence = {}
    priors = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    with torch.no_grad():
        for prior in priors:
            evidence[prior] = float(model_evidence(replay, weight.new_tensor(log_likelihood),
                                                   factors, 8, KFAC_RANK, weight.new_tensor([prior])))
    if not all(map(math.isfinite, evidence.values())):
        raise ValueError("Nonfinite Bayesian LoRA evidence")
    prior = min(evidence, key=evidence.get)

    class Inputs(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    def predict(item):
        batch = Inputs(inputs(item))
        with torch.no_grad():
            jac, mu = jacobian_mean(replay, batch, output_callback=lambda output: output)
            cov = variance(batch, jac, factors, weight.new_tensor([prior]),
                           len(item["logits"]), 8, KFAC_RANK, weight.device)
        return mu[0].tolist(), cov[0]

    return predict, {"backend": "bayesian_lora_last_block_kfac_woodbury", "prior_variance": prior,
                     "package_evidence_objective": evidence}


def _laplace_predictions(torch, train, calibration, holdout, weight, basis):
    def predict_all(predict):
        predictions = []
        for index, item in enumerate([*calibration, *holdout]):
            mu, cov = predict(item)
            # Roundoff in the Woodbury subtraction can produce tiny negative eigenvalues.
            cov = (cov.double() + cov.double().T) / 2
            eigs, vectors = torch.linalg.eigh(cov)
            if eigs.min() < -1e-5 * max(1.0, float(eigs.abs().max())):
                raise ValueError("Laplace covariance is materially indefinite")
            cov = (vectors * eigs.clamp_min(0)) @ vectors.T
            predictions.append(mc_softmax_probit_predict(mu, cov.tolist(), seed=42 + index))
        return predictions

    try:
        predict, backend = _bayesian_posterior(torch, train, weight)
        predictions = predict_all(predict)
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError, AssertionError, LookupError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        print(f"Bayesian LoRA fallback: {reason}", flush=True)
        predict, backend = _torch_posterior(torch, train, weight, basis)
        backend["bayesian_lora_fallback_reason"] = reason
        predictions = predict_all(predict)
    for item, result in zip([*calibration, *holdout], predictions):
        item.update(result)
    return backend


def _influence(torch, training, calibration, basis):
    a, qa, s, qs = basis
    by_example = defaultdict(list)
    for item in training:
        by_example[item["row"]].append(item)
    identities = [items[0] for items in by_example.values()]
    gradients = torch.stack([torch.stack([_loss_gradient(torch, item) for item in items]).mean(0)
                             for items in by_example.values()])
    route = [item for item in calibration if item["family"] == ROUTE]
    target = torch.stack([_loss_gradient(torch, item) for item in route]).mean(0)
    projected = (qs.T @ gradients @ qa).flatten(1)
    target_projected = (qs.T @ target @ qa).flatten()
    # The orthogonal complement of the retained output factor has K-FAC eigenvalue
    # zero. Use its empirical eigenbasis (within each input eigenvector) for
    # EK-FAC corrections, including directions dropped by the low-rank factor.
    rotated = gradients @ qa
    residual = rotated - qs @ (qs.T @ rotated)
    rotated_target = target @ qa
    residual_target = rotated_target - qs @ (qs.T @ rotated_target)
    extra_training, extra_target = [], []
    for i in range(len(a)):
        _, _, vh = torch.linalg.svd(residual[:, :, i], full_matrices=False)
        extra_training.append(residual[:, :, i] @ vh.T)
        extra_target.append(residual_target[:, i] @ vh.T)
    projected = torch.cat([projected, *extra_training], dim=1)
    target_projected = torch.cat([target_projected, *extra_target])
    eigenvalues = (s[:, None] * a[None, :]).flatten().tolist()
    eigenvalues += [0.0] * (projected.shape[1] - len(eigenvalues))
    # Independent reference: exact empirical curvature in the training-gradient span.
    flat = gradients.flatten(1)
    gram = flat @ flat.T / len(flat)
    rhs = -(flat @ target.flatten())
    reference = torch.linalg.solve(gram + DAMPING * torch.eye(len(flat), device=flat.device), rhs)
    result = ekfac_influence_scores(projected.tolist(), target_projected.tolist(),
                                   eigenvalues, DAMPING, reference_scores=reference.tolist())
    result["flagged"] = [{"sample_index": i, "task_id": identities[i]["task_id"],
                          "edge": identities[i]["family"][0], "score": result["scores"][i]}
                         for i in result["top_16"]]
    result["sample"] = [{"task_id": item["task_id"], "edge": item["family"][0]} for item in identities]
    return result


def _fit_scalar(items):
    def objective(log_t):
        losses = [-math.log(max(1e-300, _scaled_softmax(item["logits"], log_t)[item["label"]]))
                  for item in items]
        return statistics.fmean(losses)

    lo, hi = -4.0, 4.0
    for _ in range(60):
        left, right = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        if objective(left) < objective(right):
            hi = right
        else:
            lo = left
    return (lo + hi) / 2


def _evaluate(calibration, holdout):
    cal_groups, final_groups = defaultdict(list), defaultdict(list)
    for item in calibration:
        cal_groups[item["family"]].append(item)
    for item in holdout:
        final_groups[item["family"]].append(item)
    expected = {(edge, question[0]) for edge, questions in V3_QUESTIONS.items() for question in questions}
    if set(cal_groups) != expected or set(final_groups) != expected:
        raise ValueError("Both validation folds need every decision family")

    def fit(teacher):
        return fit_forward_only_temp_head([item["features"] for item in calibration],
                                          [item["logits"] for item in calibration],
                                          [item[teacher] for item in calibration])

    # The teacher and scalar controls are selected exclusively on calibration rows.
    def route_nll(teacher):
        items = cal_groups[ROUTE]
        return compute_ece_and_nll([item[teacher] for item in items],
                                   [item["label"] for item in items])["nll"]

    teacher_nll = {name: route_nll(name) for name in ("mc", "probit")}
    teacher = min(teacher_nll, key=teacher_nll.get)
    head = fit(teacher)
    report = {}
    for family, items in sorted(final_groups.items()):
        scalar = _fit_scalar(cal_groups[family])
        predictions = {
            "map": [softmax(item["logits"]) for item in items],
            "folded_t_1_50": [_scaled_softmax(item["logits"], math.log(INCUMBENT_T)) for item in items],
            "refitted_scalar": [_scaled_softmax(item["logits"], scalar) for item in items],
            "laplace_mc": [item["mc"] for item in items],
            "laplace_probit": [item["probit"] for item in items],
            "forward_only": [forward_only_predict(head, item["features"], item["logits"]) for item in items],
        }
        labels = [item["label"] for item in items]
        report["/".join(family)] = {"n": len(items), "refitted_temperature": math.exp(scalar),
                                   **{method: compute_ece_and_nll(probs, labels)
                                      for method, probs in predictions.items()}}
    return report, {**head, "teacher": teacher, "feature_source": "lm_head_input_last_token_prefix",
                    "feature_count": FEATURE_COUNT, "log_temperature_clip": [-4, 4]}, teacher_nll


def _latency(torch, model, tokenizer, target, final_rows, holdout, head, incumbent_p50):
    route_rows = [row for row in final_rows if row["edge"] == ROUTE[0]]
    route_items = [item for item in holdout if item["family"] == ROUTE]
    samples = []
    # Route-family head timings include both native pre_routing cues per query.
    items_by_row = defaultdict(list)
    for item in holdout:
        if item["family"][0] == ROUTE[0]:
            items_by_row[item["row"]].append(item)
    for _ in range(10):
        for items in items_by_row.values():
            start = time.perf_counter_ns()
            for item in items:
                forward_only_predict(head, item["features"], item["logits"])
            samples.append((time.perf_counter_ns() - start) / 1e6)

    # Measure delivery of the compact feature slice from the already computed hidden state.
    transfers = []
    for _ in range(8):
        hidden = torch.zeros(FEATURE_COUNT, dtype=torch.bfloat16, device=model.device)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        hidden.float().tolist()
        transfers.append((time.perf_counter_ns() - start) / 1e6)
    overhead = statistics.median(samples) + 2 * statistics.median(transfers)
    colab_p50 = None
    if incumbent_p50 is None:
        _, durations = _collect(torch, model, tokenizer, target, route_rows[:32], curvature=False)
        colab_p50 = statistics.median(durations)
    baseline = incumbent_p50 if incumbent_p50 is not None else colab_p50
    return {"route_queries": len(route_items), "head_only_p50_ms": statistics.median(samples),
            "estimated_incremental_p50_ms": overhead, "colab_forward_proxy_p50_ms": colab_p50,
            "incumbent_8198_p50_ms": incumbent_p50, "estimated_serving_p50_ms": baseline + overhead,
            "baseline_source": "operator_supplied_8198" if incumbent_p50 is not None else "colab_proxy",
            "production_latency_verified": False}


def _install():
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run([*pip, "transformers>=5.2", "peft", "accelerate"], check=True, timeout=360)
    errors = []
    for source in ("bayesian-lora", "git+https://github.com/MaximeRobeyns/bayesian_lora.git"):
        try:
            subprocess.run([*pip, source], check=True, timeout=180)
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
    print("Bayesian LoRA installation unavailable: " + "; ".join(errors), flush=True)


def _unique(root, name):
    matches = sorted(root.rglob(name))
    if len(matches) != 1 or not matches[0].is_file():
        raise ValueError(f"Expected exactly one {name} in the bundle")
    return matches[0]


def _bundle_inputs(root, bundle):
    # Reject special files and links before extracting. The data filter also enforces containment.
    root.mkdir()
    with tarfile.open(bundle, "r:gz") as archive:
        members = archive.getmembers()
        if any(not (member.isfile() or member.isdir()) for member in members):
            raise ValueError("Bundle must contain only regular files and directories")
        archive.extractall(root, members=members, filter="data")
    paths = [_unique(root, f"dm_counterfactual_v3_dropin_{split}.jsonl") for split in ("train", "val")]
    adapter = _unique(root, "adapter_config.json")
    weights = adapter.with_name("adapter_model.safetensors")
    if json.loads(adapter.read_text()).get("r") != 8 or not weights.is_file():
        raise ValueError("Expected an r=8 PEFT adapter with safetensors weights")
    rows = [[json.loads(line) for line in path.read_text().splitlines() if line.strip()] for path in paths]
    train, val = rows
    if (len(train), len(val)) != (2575, 455):
        raise ValueError("Expected 2575 train and 455 validation rows")
    if {_cluster(row) for row in train} & {_cluster(row) for row in val}:
        raise ValueError("Train and validation task clusters overlap")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [*paths, adapter, weights]}
    return train, val, adapter.parent, hashes


def _run_experiment(args, work, receipt):
    train, val, adapter, hashes = _bundle_inputs(work / "bundle", args.bundle)
    sampled = _stratified_sample(train, 256)
    calibration_rows, final_rows = _validation_folds(val)
    receipt.update({"inputs_sha256": hashes, "split": {
        "train_rows": len(train), "validation_rows": len(val), "curvature_rows": len(sampled),
        "calibration_rows": len(calibration_rows), "final_rows": len(final_rows),
        "calibration_clusters": sorted({_cluster(row) for row in calibration_rows}),
        "final_clusters": sorted({_cluster(row) for row in final_rows})}})
    _install()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Run on a Colab CUDA GPU with BF16 support")
    receipt["cuda_device"] = torch.cuda.get_device_name()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if [tokenizer.encode(key, add_special_tokens=False) for key in "ABCD"] != [[i] for i in OPTION_IDS]:
        raise ValueError("KnowLine answer option token IDs changed")
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    receipt["model_revision"] = getattr(model.config, "_commit_hash", None)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    targets = [(name, module) for name, module in model.named_modules()
               if name.endswith(".mlp.down_proj.lora_B.default") and re.search(r"\.layers\.\d+\.", name)]
    if not targets:
        raise ValueError("Adapter is missing the final decoder MLP down_proj LoRA-B target")
    name, target = max(targets, key=lambda pair: int(re.search(r"\.layers\.(\d+)\.", pair[0])[1]))
    last_layer = model.config.text_config.num_hidden_layers - 1
    if f".layers.{last_layer}." not in name or target.in_features != 8:
        raise ValueError("Expected rank-eight LoRA-B in the final text block")
    target.weight.requires_grad_(True)
    receipt["target_module"] = name
    train_items, _ = _collect(torch, model, tokenizer, target, sampled, curvature=True)
    calibration, _ = _collect(torch, model, tokenizer, target, calibration_rows, curvature=True)
    holdout, _ = _collect(torch, model, tokenizer, target, final_rows, curvature=True)
    target.weight.requires_grad_(False)
    basis = _kfac_basis(torch, train_items)
    receipt["laplace"] = _laplace_predictions(torch, train_items, calibration, holdout,
                                              target.weight.detach().float(), basis)
    receipt["influence"] = _influence(torch, train_items, calibration, basis)
    report, head, selection = _evaluate(calibration, holdout)
    receipt["final_holdout"] = report
    receipt["selection_route_teacher_nll"] = selection
    receipt["latency"] = _latency(torch, model, tokenizer, target, final_rows, holdout,
                                  head, args.incumbent_serving_p50_ms)
    receipt["gate"] = evaluate_knowline_gate(receipt)
    return head


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _pack(output, artifacts):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tar.gz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for path in sorted(artifacts.iterdir()):
                archive.add(path, arcname=path.name)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def _colab_run(args, plan):
    started = time.monotonic()
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(20):
            print(f"{JOB} heartbeat elapsed={time.monotonic() - started:.0f}s", flush=True)

    def deadline(_signum, _frame):
        raise TimeoutError(f"{JOB} exceeded its wall-clock allocation")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    previous = signal.signal(signal.SIGALRM, deadline)
    receipt = {**plan, "status": "running"}
    try:
        with tempfile.TemporaryDirectory(prefix="knowline-laplace-") as directory:
            work = Path(directory)
            artifacts = work / "artifacts"
            artifacts.mkdir()
            # Reserve ten seconds of the wall-clock allocation for the receipt.
            signal.setitimer(signal.ITIMER_REAL, WALL_SECONDS - 10)
            try:
                head = _run_experiment(args, work, receipt)
                _write_json(artifacts / "forward_only_temp_head.json", head)
                receipt["status"] = "complete"
            except BaseException as exc:
                receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                signal.setitimer(signal.ITIMER_REAL, max(0.001, WALL_SECONDS - (time.monotonic() - started)))
                receipt["elapsed_seconds"] = time.monotonic() - started
                receipt["elapsed_g4_hours_one_gpu"] = receipt["elapsed_seconds"] / 3600
                _write_json(artifacts / "KNOWLINE-LAPLACE-EKFAC-1.json", receipt)
                _pack(args.output, artifacts)
                print(f"Packed {args.output}", flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        stop.set()
        thread.join()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--colab-run", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--incumbent-serving-p50-ms", type=float)
    args = parser.parse_args(argv)
    if args.incumbent_serving_p50_ms is not None and not 0 < args.incumbent_serving_p50_ms < math.inf:
        parser.error("--incumbent-serving-p50-ms must be positive and finite")
    plan = {"job": JOB, "base_model": MODEL, "adapter_rank": 8, "curvature_mode": "kfac_lowrank",
            "budget_cap_g4_hours": WALL_SECONDS / 3600, "wall_cap_seconds": WALL_SECONDS,
            "latency_gate_ms": LATENCY_MS, "incumbent_ece": INCUMBENT_ECE,
            "incumbent_folded_temperature": INCUMBENT_T, "incumbent_serving_port": 8198,
            "influence_mode": "ekfac", "influence_examples": 256, "mc_samples": 256,
            "option_token_ids": dict(zip("ABCD", OPTION_IDS)), "calibration_group": "task_id",
            "control": "refitted_scalar", "bundle": str(args.bundle), "output": str(args.output)}
    validate_laplace_config(plan)
    if args.colab_run or (not (args.plan or args.dry_run) and args.bundle.is_file()):
        _colab_run(args, plan)
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
