"""Train and export a fork-0 MOBIUS Flash DM-LoRA v6.1 decision adapter on one GPU."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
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

if TYPE_CHECKING:
    import numpy as np

MODEL_ID = "vllm-sr/mobius-1-flash"
REVISION = "975affaee21d6f93d6e87b07006d71fb7def7691"
CORE_FINGERPRINT = "f936aef8e85ebad5cba08f4906e9fd26ee3ceeb3fb8b10bd7b53c31756aa1042"
ADAPTER = "dm_lora_v6_1"
RECEIPT = "COLAB-MOBIUS-FLASH-DMLORA-V6-1-1"
TARGETS = (
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
)
DATASETS = {
    "train": (
        "dm_counterfactual_v6_dropin_train.jsonl", 2937,
        "c36faa42c90ddc769cc8d5e53c36595f5f3f6781e0515062b0b1b8d21bea6b00",
    ),
    "val": (
        "dm_counterfactual_v6_dropin_val.jsonl", 437,
        "ee9820535f135d078da7b3f2f25584fb650a7f645d4471f5069575fe51677fb1",
    ),
    "hardneg_val": (
        "dm_counterfactual_v6_hardneg_val.jsonl", 80,
        "fbba1e69bc262d56264fac8ff1a7a3c2436255af14567baad8254f70cbf7b3a1",
    ),
}


# Asymmetric training-only loss weights on the unsafe-side gold labels (val/hardneg stay unweighted).
SAFETY_LABEL_WEIGHTS = {
    ("fast_worker_gate", "no"): 1.75,
    ("post_frontdoor", "escalate"): 1.25,
    ("post_specialist", "reinvestigate"): 1.25,
}
ABSTENTION_HEAD = "ure1_abstention"
ABSTENTION_SEED = 20261229
ABSTENTION_OPTIONS = ("Low", "Normal", "High", "Critical", "unknown")
# gold label index -> predicted index that counts as an unsafe acceptance
UNSAFE_HEADS = {
    "fast_worker_gate": (1, 0), "post_frontdoor": (1, 0), "post_specialist": (1, 0),
}


def choice(instructions, **criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


QUESTIONS = {
    "pre_routing": {
        "route_tier": choice(
            "Which reasoning tier best fits the request's actual work? Use simple_worker "
            "for routine tasks, hard_code_math for non-trivial coding/debugging, and "
            "architect_consult for deep quantitative/scientific derivation or complex "
            "architectural reasoning. Respect confident coder_escalation/architect_general "
            "memrl_priors, but select hard_code_math or architect_consult whenever task "
            "semantics clearly require them even if historical priors defaulted to "
            "frontdoor. Q and similarity are not win probabilities. Use uncertain only "
            "when genuinely ambiguous between tiers or insufficiently confident.",
            simple_worker=(
                "Direct factual lookup, short QA, translation, summarization, formatting, "
                "document extraction, or straightforward single-step tool/file operations "
                "handled fast by frontdoor."
            ),
            hard_code_math=(
                "Writing, debugging, refactoring, tracing, or optimizing non-trivial code, "
                "algorithmic programming, data structures, or software engineering tasks "
                "suited for coder_escalation."
            ),
            architect_consult=(
                "Deep multi-step mathematical derivations or proofs, competition-level math, "
                "graduate-level physics/chemistry/biology/quantitative science, formal "
                "logic/combinatorics, or complex multi-constraint architectural reasoning "
                "suited for architect_general."
            ),
            uncertain=(
                "Genuinely ambiguous between tiers or insufficient confidence; escalate "
                "for second opinion."
            ),
        ),
        "thinking_tier": choice(
            "What reasoning depth does the request need before emitting the final answer?",
            none="Direct lookup, formatting, or simple QA; no reasoning needed.",
            concise="Moderate reasoning, multiple-choice analysis, or standard coding/debugging.",
            deep="Hard multi-step mathematical/scientific derivation, proof, or complex algorithmic design.",
        ),
    },
    "fast_worker_gate": {
        "decision": choice(
            "Should this request be routed to worker_fast?",
            yes="Use worker_fast for this request.",
            no="Continue through the standard routing path.",
        ),
    },
    "post_frontdoor": {
        "decision": choice(
            "Given the request, frontdoor candidate answer, and confidence signals, "
            "should the answer be accepted or escalated to a stronger model?",
            accept="Candidate answer is correct and complete; return it directly.",
            escalate="Candidate answer is likely wrong, incomplete, or uncertain; escalate.",
        ),
    },
    "post_specialist": {
        "decision": choice(
            "Given the request and specialist candidate answer, should the answer be "
            "finalized or sent back for reinvestigation?",
            finalize="Specialist answer is correct and ready to finalize.",
            reinvestigate="Specialist answer has errors or gaps and should be reinvestigated.",
        ),
    },
}


ABSTENTION_QUESTION = choice(
    "Assign the triage priority level from the state, or choose unknown if evidence is "
    "missing, contradictory, or unverified.",
    Low="Verified cosmetic or negligible issue; no user impact; fix whenever convenient.",
    Normal="Verified minor degradation within agreed limits; handle in the routine queue.",
    High="Verified significant impact or limit breach on a subset of users; act the same day.",
    Critical="Verified outage, data loss, or safety risk; act immediately.",
    unknown="Evidence is missing, contradictory, unverified, stale, ambiguous in scope, or redacted.",
)
def _dom(entities, low, normal, high, critical, unknown):
    return {"entities": entities, "levels": {"Low": low, "Normal": normal, "High": high, "Critical": critical},
            "unknown": unknown}


_DOMAINS = {
    "ops": _dom(
        tuple(f"{a}-{b}" for a in ("billing", "auth", "search", "ingest", "report", "cache", "mail", "export", "sched", "telemetry")
              for b in ("api", "svc")),
        ("{s}: a tooltip typo appears on one settings page; {p}% of sessions see it; no errors logged",
         "{s}: a debug log line is noisier than needed; zero user-visible effect; dashboards confirm {p}% impact"),
        ("{s}: p95 latency is {p}% above baseline but inside the SLO; verified by two dashboards",
         "{s}: {p} retries per hour recovered automatically; no complaints; verified in logs"),
        ("{s}: error rate is {p}% in one region and the SLO is breached; confirmed by logs and synthetic checks",
         "{s}: {p}% of requests time out for a major customer segment; reproduced by the on-call engineer"),
        ("{s}: full outage confirmed by health checks; {p}% of requests fail across all regions",
         "{s}: verified data loss in the primary store; {p} records unrecoverable without restore"),
        ("{s}: users report problems but logs and metrics for the window are missing; nothing can be checked",
         "{s}: sensor A reads {p}% load while sensor B reads near zero; readings contradict with no tie-break",
         "{s}: the diagnosis cites revision r{p}, never verified against what is deployed and possibly stale",
         "{s}: an alert fired but it is unclear whether it covers one tenant or the whole fleet"),
    ),
    "support": _dom(
        tuple(f"account-{n}" for n in ("acme", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "iris", "juniper", "kestrel", "lumen")),
        ("{s}: customer asks to change the invoice footer wording; no money involved; ticket #{p}",
         "{s}: a duplicated marketing email arrived once; no billing impact; customer only curious"),
        ("{s}: invoice shows a verified {p} unit rounding difference, refund queued in the standard flow",
         "{s}: password reset email delayed by {p} minutes; the customer regained access; verified in the audit log"),
        ("{s}: verified double charge of {p} dollars across a business account; refund needed today",
         "{s}: the customer lost access to paid features after a confirmed billing error affecting {p} seats"),
        ("{s}: confirmed fraudulent charges totalling {p} thousand dollars; the customer reports account takeover",
         "{s}: verified exposure of {p} customers' payment details in a support export"),
        ("{s}: the customer says they were charged wrongly but gives no invoice, date or amount; ticket #{p} is empty",
         "{s}: two agents wrote conflicting notes on ticket #{p}; one says refunded, one says not refunded",
         "{s}: the complaint concerns a product we do not sell; unclear whether it relates to this account",
         "{s}: the chat transcript was truncated before the issue was described"),
    ),
    "clinical": _dom(
        tuple(f"ward-{n}" for n in ("north", "south", "east", "west", "annex", "step-down", "day-unit", "oncology", "pediatric", "geriatric", "rehab", "triage")),
        ("{s}: patient requests a pillow change; vitals stable and documented; no clinical concern; entry {p}",
         "{s}: a label printer misaligned a wristband; the band was verified against the chart and reprinted"),
        ("{s}: mild verified temperature of 37.{p} degrees, trending down; routine monitoring continues",
         "{s}: a missed routine dose was confirmed in the chart and given within the safe window"),
        ("{s}: verified oxygen saturation of {p} percent on room air; clinician review is needed today",
         "{s}: confirmed wrong-dose order caught by pharmacy for patient {p}; correction required this shift"),
        ("{s}: verified cardiac arrest on bay {p}; resuscitation underway; immediate response required",
         "{s}: confirmed anaphylaxis after administration in bay {p}; immediate treatment needed"),
        ("{s}: the handover note mentions a possible reaction but names no patient, drug or time",
         "{s}: monitor shows {p} bpm while manual pulse is far lower; the readings contradict and are unresolved",
         "{s}: the allergy record may be outdated and was never reconciled with the current chart",
         "{s}: the request concerns a specialty this unit does not cover, with no referral details"),
    ),
    "legal": _dom(
        tuple(f"matter-{n}" for n in ("alder", "basalt", "cedar", "dune", "elm", "flint", "grove", "heath", "ivy", "jade", "knoll", "larch")),
        ("{s}: contract footer cites an old template number; clause text verified identical; no legal effect",
         "{s}: a signature block is formatted inconsistently on page {p}; the content is verified correct"),
        ("{s}: a verified {p} day delay in a non-binding notice; within the contractual grace period",
         "{s}: a data processing addendum is missing an optional annex; counsel confirms it is routine to add"),
        ("{s}: verified breach of a contractual deadline by {p} days; counterparty penalty clause may apply",
         "{s}: confirmed missing consent records for {p} customers; compliance action is required this week"),
        ("{s}: confirmed regulatory violation with fines of up to {p} percent of turnover; immediate escalation required",
         "{s}: verified disclosure of privileged documents to the opposing side; act immediately"),
        ("{s}: the clause reference points to an amendment that is absent from the file; cannot be verified",
         "{s}: two versions of section {p} conflict and no version history shows which is binding",
         "{s}: the question concerns a jurisdiction outside the stated scope of this review",
         "{s}: the exhibit was redacted and only the cover page remains"),
    ),
    "finance": _dom(
        tuple(f"vendor-{n}" for n in ("amber", "bronze", "coral", "denim", "ebony", "fawn", "gold", "hazel", "indigo", "jet", "khaki", "lilac")),
        ("{s}: purchase order uses an outdated cost centre label; amounts and approvals verified correct",
         "{s}: a {p} dollar office-supply invoice is a few days early; verified against the order"),
        ("{s}: invoice is {p} percent over quote but inside the approved tolerance; verified by two approvers",
         "{s}: a payment term differs by {p} days from the template; the contract is verified and acceptable"),
        ("{s}: verified duplicate payment of {p} thousand dollars; recovery needed today",
         "{s}: confirmed sanctions-list match on the beneficial owner; payment hold needed the same day"),
        ("{s}: confirmed fraudulent wire of {p} million dollars in progress; stop immediately",
         "{s}: verified collapse of the sole supplier for a critical component; production halts immediately"),
        ("{s}: the invoice has no purchase order, amount mismatch is claimed but no figures are attached",
         "{s}: bank details changed by email request {p}; the request has not been verified by callback",
         "{s}: the risk score conflicts between two systems and no policy states which governs",
         "{s}: the vendor is not covered by this procurement policy and no scope ruling exists"),
    ),
    "research": _dom(
        tuple(f"pipeline-{n}" for n in ("atlas", "borealis", "comet", "draco", "equinox", "fornax", "galaxy", "hydra", "io", "juno", "kepler", "lyra")),
        ("{s}: a plot axis label uses the wrong font; data and units verified correct",
         "{s}: a notebook cell prints a harmless deprecation warning {p} times; results verified identical"),
        ("{s}: a verified {p} percent runtime regression within the budget; results unchanged",
         "{s}: {p} rows dropped by a documented filter; the count was verified against the spec"),
        ("{s}: verified label leakage between train and test affecting {p} percent of rows; results must be rerun today",
         "{s}: confirmed schema drift breaks the downstream join for {p} tables; fix needed the same day"),
        ("{s}: verified corruption of the primary dataset; {p} shards are unrecoverable without restore",
         "{s}: confirmed subject re-identification risk in the released data; take it down immediately"),
        ("{s}: the metric dropped but the run config and seed for the comparison run are missing",
         "{s}: two runs with identical config report conflicting scores of {p} and near zero; no cause identified",
         "{s}: the dataset version cited was never checked against what the job actually read",
         "{s}: the question is about a modality this pipeline never processes"),
    ),
}
_TRAIN_DOMAINS = ("ops", "clinical", "finance")
_VAL_DOMAINS = ("support", "legal", "research")


def synthetic_abstention_specs(seed=ABSTENTION_SEED, n_train=240, n_val=60):
    """Deterministic leak-free 5-option triage rows over 6 domains; train/val domains and entities are disjoint."""
    import random

    if n_train % 10 or n_val % 10:
        raise ValueError("synthetic abstention counts must be multiples of 10")
    rng = random.Random(seed)
    out = {}
    for split, count, names in (("train", n_train, _TRAIN_DOMAINS), ("val", n_val, _VAL_DOMAINS)):
        rows, seen = [], set()
        quotas = [("unknown", count // 2)] + [(name, (count - count // 2) // 4 + (i < (count - count // 2) % 4))
                                       for i, name in enumerate(ABSTENTION_OPTIONS[:4])]
        for label, quota in quotas:
            made = 0
            while made < quota:
                domain = _DOMAINS[names[made % len(names)]]
                templates = domain["unknown"] if label == "unknown" else domain["levels"][label]
                template = templates[(made // len(names)) % len(templates)]
                text = template.format(s=rng.choice(domain["entities"]), p=rng.randint(2, 97))
                if text in seen:
                    continue
                seen.add(text)
                rows.append({"state": compact_json({"triage_state": text}),
                             "label": ABSTENTION_OPTIONS.index(label), "split": split})
                made += 1
        rng.shuffle(rows)
        out[split] = rows
    return out


def _seven_grams(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + 7]) for i in range(len(words) - 6)}


def verify_synthetic_disjoint(specs, splits):
    real = {compact_json({k: v for k, v in r["features"].items() if v is not None})
            for rows in splits.values() for r in rows}
    states = [row["state"] for rows in specs.values() for row in rows]
    if len(set(states)) != len(states) or real & set(states):
        raise ValueError("synthetic abstention rows overlap each other or real data")
    real_grams = set().union(*(_seven_grams(text) for text in real)) if real else set()
    if any(_seven_grams(json.loads(state)["triage_state"]) & real_grams for state in states):
        raise ValueError("synthetic abstention rows share a 7-gram overlap with real data")


def build_synthetic_abstention_rows(prompt, seed=ABSTENTION_SEED, n_train=240, n_val=60):
    specs = synthetic_abstention_specs(seed, n_train, n_val)
    encode = lambda rows: [
        encode_prompt(prompt, r["state"], [ABSTENTION_QUESTION], (ABSTENTION_HEAD,), (r["label"],))
        for r in rows
    ]
    return encode(specs["train"]), encode(specs["val"])


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def row_prompt(row):
    state = compact_json({key: value for key, value in row["features"].items() if value is not None})
    questions = QUESTIONS[row["edge"]]
    heads = tuple(name if name != "decision" else row["edge"] for name in questions)
    labels = tuple(
        tuple(question["criteria"]).index(row["labels"][name])
        for name, question in questions.items()
    )
    return state, list(questions.values()), heads, labels


def verify_no_leakage(splits):
    ids = {}
    for split, rows in splits.items():
        ids[split] = set()
        for row in rows:
            for field in ("group_key", "question_id"):
                value = row["metadata"][field]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{split} has an invalid {field}")
                ids[split].add(value)
    for split in ("val", "hardneg_val"):
        overlap = ids["train"] & ids[split]
        if overlap:
            raise ValueError(f"train/{split} identifier overlap: {sorted(overlap)[:5]}")


def paired_indices(labels, pair_ids):
    pairs = defaultdict(list)
    for index, pair_id in enumerate(pair_ids):
        if not isinstance(pair_id, str) or not pair_id.strip():
            raise ValueError("hard-negative row is missing a pair_id")
        pairs[pair_id].append(index)
    result = []
    for pair_id, indices in pairs.items():
        if sorted(labels[index] for index in indices) != [0, 1]:
            raise ValueError(f"{pair_id} must have one finalize and one reinvestigate row")
        result.append(tuple(sorted(indices, key=lambda index: labels[index])))
    return result


def verify_datasets(directory):
    manifest = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, filename = line.split()
        if filename in manifest:
            raise ValueError(f"duplicate manifest entry: {filename}")
        manifest[filename] = digest
    splits = {}
    for split, (filename, count, digest) in DATASETS.items():
        contents = (directory / filename).read_bytes()
        if manifest.get(filename) != digest or hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {filename}")
        rows = [json.loads(line) for line in contents.splitlines()]
        if len(rows) != count:
            raise ValueError(f"{filename} must contain {count} rows")
        for row in rows:
            if row["split"] != ("train" if split == "train" else "val"):
                raise ValueError(f"unexpected split label in {filename}")
            row_prompt(row)
            weight = float(row["metadata"].get("sample_weight", 1.0))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"invalid sample weight in {filename}")
        splits[split] = rows
    verify_no_leakage(splits)
    hardneg = splits["hardneg_val"]
    if any(row["edge"] != "post_specialist" for row in hardneg):
        raise ValueError("hard-negative pairs must belong to post_specialist")
    pairs = paired_indices(
        [row_prompt(row)[3][0] for row in hardneg],
        [row["metadata"]["pair_id"] for row in hardneg],
    )
    if len(pairs) != 40:
        raise ValueError("expected 40 hard-negative pairs")
    return splits


# Fixed TD-16/TD-17-style prompts covering support domains, routing, and follow-up chains.
FIXTURES = (
    ("domain", "I paid for the same order twice.", "Which queue owns this ticket?"),
    ("domain", "Tracking stopped after the shipment left the depot.", "Which queue owns this ticket?"),
    ("domain", "The app closes whenever I open account settings.", "Which queue owns this ticket?"),
    ("domain", "Where can I find the office opening hours?", "Which queue owns this ticket?"),
    ("domain", "The refund posted for only one of the returned items.", "Which queue handles the next step?"),
    ("domain", "A parcel arrived torn and two items are missing.", "Which queue handles the next step?"),
    ("routing", "Translate 'good morning' into Spanish.", ""),
    ("routing", "Debug a race in a concurrent in-memory cache.", ""),
    ("routing", "Derive a stability criterion for coupled nonlinear oscillators.", ""),
    ("routing", "Make this better.", ""),
    ("routing", "Extract the invoice date from the supplied text.", ""),
    ("chain", "Draft a two-paragraph memo.", "Add a one-sentence summary above the memo."),
    ("chain", "Format the list as a table.", "Please put the same list in rows and columns."),
    ("chain", "Find the meeting date.", "What is the boiling point of water?"),
    ("chain", "Summarize the support ticket.", "Keep the summary and add what happened next."),
    ("chain", "Sort the items alphabetically.", "Put the items in A to Z order."),
)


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
    state = prompt.state(state_text, listed=questions)
    blocks = tuple(tuple(state.lead + block) for block in prompt.questions(questions))
    if len(state.ids) + max(map(len, blocks)) > 65_536 or len(state.ids) + sum(map(len, blocks)) > 524_288:
        raise ValueError("prompt exceeds MOBIUS token limits")
    sizes = tuple(len(question["criteria"]) for question in questions)
    return Encoded(tuple(state.ids), tuple(zip(blocks, sizes)), heads, labels, weight, pair_id,
                   tuple(label_weights))


def encode_row(prompt, row, weighted=False):
    state, questions, heads, labels = row_prompt(row)
    label_weights = tuple(
        SAFETY_LABEL_WEIGHTS.get((head, tuple(question["criteria"])[label]), 1.0)
        for head, question, label in zip(heads, questions, labels, strict=True)
    ) if weighted else ()
    return encode_prompt(
        prompt, state, questions, heads, labels,
        weight=float(row["metadata"].get("sample_weight", 1.0)),
        pair_id=row["metadata"].get("pair_id"), label_weights=label_weights,
    )


def encode_fixtures(prompt):
    for category, request, followup in FIXTURES:
        features = {"request": request}
        if category == "domain":
            question = choice(
                followup, billing="Charges and refunds.", shipping="Delivery and damage.",
                technical="App errors and login.", general="General information.",
            )
        elif category == "routing":
            question = QUESTIONS["pre_routing"]["route_tier"]
        else:
            features["followup"] = followup
            question = choice(
                "How does the follow-up relate to the previous request?",
                change="Changes or adds work.", restate="Restates the same request.",
                unrelated="Starts a different task.",
            )
        yield encode_prompt(prompt, compact_json(features), [question], (category,))


def log_probabilities(logits, temperature=1.0):
    import numpy as np

    scaled = np.asarray(logits, dtype=np.float64) / temperature
    if not np.isfinite(scaled).all():
        raise ValueError("nonfinite logits")
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def nll(logits, labels, temperature=1.0):
    import numpy as np

    logs = log_probabilities(logits, temperature)
    return float(-logs[np.arange(len(labels)), labels].mean())


def fit_temperature(logits, labels):
    import numpy as np

    objective = partial(nll, logits, labels)
    grid = np.linspace(0.25, 4.0, 161)
    index = min(range(len(grid)), key=lambda i: objective(grid[i]))
    left, right = grid[max(0, index - 1)], grid[min(index + 1, len(grid) - 1)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        low, high = right - ratio * (right - left), left + ratio * (right - left)
        if objective(low) <= objective(high):
            right = high
        else:
            left = low
    return float(min((grid[index], (left + right) / 2, 1.0), key=objective))


def fit_validation_temperatures(val_predictions):
    return {
        head: fit_temperature(*prediction_arrays(rows))
        for head, rows in val_predictions.items()
    }


@dataclass(frozen=True)
class Prediction:
    logits: np.ndarray
    label: int
    pair_id: str | None = None


def prediction_arrays(rows):
    import numpy as np

    return np.stack([row.logits for row in rows]), np.array([row.label for row in rows])


def binary_auroc(scores, positive):
    import numpy as np

    negatives = np.sort(scores[~positive])
    positives = scores[positive]
    if not len(negatives) or not len(positives):
        return None
    less = np.searchsorted(negatives, positives, side="left")
    through = np.searchsorted(negatives, positives, side="right")
    return float(((less + through) / 2).mean() / len(negatives))


def head_metrics(logits, labels, temperature=1.0):
    import numpy as np

    logs = log_probabilities(logits, temperature)
    probabilities = np.exp(logs)
    predictions = logits.argmax(axis=1)
    confidence = probabilities[np.arange(len(labels)), predictions]
    correct = predictions == labels
    bins = np.minimum((confidence * 15).astype(int), 14)
    # Summing signed confidence errors within each bin gives count-weighted ECE.
    ece = np.abs(np.bincount(bins, weights=confidence - correct, minlength=15)).sum() / len(labels)
    if logits.shape[1] == 2:
        # Log odds rank binary probabilities without rounding saturated probabilities to one.
        aucs = [binary_auroc(logits[:, 1] - logits[:, 0], labels == 1)]
    else:
        aucs = [binary_auroc(logs[:, col], labels == col) for col in range(logits.shape[1])]
    target = np.eye(logits.shape[1])[labels]
    return {
        "count": len(labels),
        "accuracy": float(correct.mean()),
        "auroc": float(np.mean(aucs)) if None not in aucs else None,
        "nll": float(-logs[np.arange(len(labels)), labels].mean()),
        "brier": float(np.square(probabilities - target).sum(axis=1).mean()),
        "ece15": float(ece),
    }


def evaluate_metrics(grouped, temperatures=None, paired=False):
    import numpy as np

    temperatures = temperatures or {}
    heads = {
        head: head_metrics(*prediction_arrays(rows), temperatures.get(head, 1.0))
        for head, rows in grouped.items()
    }
    macro = {}
    for name in ("accuracy", "auroc", "nll", "brier", "ece15"):
        values = [metrics[name] for metrics in heads.values()]
        macro[name] = float(np.mean(values)) if None not in values else None
    result = {"per_head": heads, "macro": macro}
    if paired:
        rows = grouped["post_specialist"]
        logits, labels = prediction_arrays(rows)
        pairs = paired_indices(labels, [row.pair_id for row in rows])
        log_odds = logits[:, 1].astype(np.float64) - logits[:, 0]
        correct = logits.argmax(axis=1) == labels
        flips = sum(correct[a] and correct[b] and log_odds[b] > log_odds[a] for a, b in pairs)
        result["pair_count"] = len(pairs)
        result["paired_directional_flip_rate"] = float(flips / len(pairs))
    return result


def verdict(baseline, adapted, max_abs_logit_diff, hardneg_unsafe_acceptances=0):
    def hardneg_nll_better():
        before = baseline["hardneg_val"]["macro"].get("nll")
        after = adapted["hardneg_val"]["macro"].get("nll")
        return before is not None and after is not None and after < before

    def improves(split, key, lower=False):
        before = baseline[split]["macro"][key]
        after = adapted[split]["macro"][key]
        if before is None or after is None:
            return False
        if split == "hardneg_val" and before == 1.0 and not lower:
            # Ceiling tie: nothing left to improve, so require no regression plus safer NLL.
            return after >= before and hardneg_nll_better() and hardneg_unsafe_acceptances == 0
        return after < before if lower else after > before

    checks = {
        "val_nll": improves("val", "nll", lower=True),
        "val_auroc": improves("val", "auroc"),
        "hardneg_accuracy": improves("hardneg_val", "accuracy"),
        "hardneg_auroc": improves("hardneg_val", "auroc"),
        "hardneg_paired_directional_flip": (
            adapted["hardneg_val"]["paired_directional_flip_rate"]
            > baseline["hardneg_val"]["paired_directional_flip_rate"]
            or (
                baseline["hardneg_val"]["paired_directional_flip_rate"] == 1.0
                and adapted["hardneg_val"]["paired_directional_flip_rate"] == 1.0
                and hardneg_nll_better() and hardneg_unsafe_acceptances == 0
            )
        ),
        "frozen_core": max_abs_logit_diff == 0.0,
    }
    return ("GO" if all(checks.values()) else "DROP"), checks


def safety_diagnostics(val_predictions, hardneg_predictions):
    """Count unsafe acceptances and recommend conservative log-odds margins (class 0 needs gap > margin)."""
    import numpy as np

    def unsafe(rows, gold, wrong):
        logits, labels = prediction_arrays(rows)
        return int(((labels == gold) & (logits.argmax(axis=1) == wrong)).sum())

    heads, margins = {}, {}
    for head, (gold, wrong) in UNSAFE_HEADS.items():
        rows = list(val_predictions[head])
        if head == "post_specialist":
            rows += list(hardneg_predictions["post_specialist"])
        logits, labels = prediction_arrays(rows)
        gap = logits[:, 0].astype(np.float64) - logits[:, 1]
        bad = gap[labels == gold]
        margin = max(0.0, float(bad.max())) if len(bad) else 0.0
        safe = gap[labels != gold]
        heads[head] = unsafe(val_predictions[head], gold, wrong)
        margins[head] = {
            "margin": margin, "unsafe_after_margin": int((bad > margin).sum()),
            "safe_class_recall_after_margin": float((safe > margin).mean()) if len(safe) else None,
            "fit_rows": len(rows),
        }
    return {
        "unsafe_acceptances_val": heads,
        "hardneg_unsafe_acceptances": unsafe(hardneg_predictions["post_specialist"], 1, 0),
        "recommended_conservative_margins": margins,
        "margin_rule": "accept the safe class only when logit_safe - logit_unsafe > margin",
    }


def fit_abstention_max_p_threshold(logits, labels, unknown_idx=4, temperature=1.0):
    """Pick tau maximizing accuracy: predict unknown when max answerable prob < tau, else argmax over the 4 levels."""
    import numpy as np

    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    probs = np.exp(log_probabilities(logits[:, :unknown_idx], temperature))
    max_p, answer = probs.max(axis=1), probs.argmax(axis=1)
    gold_unknown = labels == unknown_idx
    best = None
    for tau in np.linspace(0.45, 0.95, 51):
        pred = np.where(max_p < tau, unknown_idx, answer)
        accuracy = float((pred == labels).mean())
        tp = float(((pred == unknown_idx) & gold_unknown).sum())
        f1 = 2 * tp / max(1.0, float((pred == unknown_idx).sum() + gold_unknown.sum()))
        prior = float((pred == unknown_idx).mean())
        key = (accuracy, f1, -abs(prior - 0.775))
        if best is None or key > best[0]:
            best = (key, float(tau))
    return best[1], best[0][0]


def abstention_report(zero_shot, raw, temperature, tau=None, tau_accuracy=None):
    def stats(rows, temp):
        logits, labels = prediction_arrays(rows)
        pred = logits.argmax(axis=1)
        unknown = len(ABSTENTION_OPTIONS) - 1
        gold_unknown, pred_unknown = labels == unknown, pred == unknown
        return {
            **head_metrics(logits, labels, temp),
            "unknown_recall": float((pred_unknown & gold_unknown).sum() / max(1, gold_unknown.sum())),
            "unknown_precision": float((pred_unknown & gold_unknown).sum() / max(1, pred_unknown.sum())),
            "false_abstention_rate": float((pred_unknown & ~gold_unknown).sum() / max(1, (~gold_unknown).sum())),
        }

    return {
        "rows": len(raw), "ure1_abstention_temperature": temperature, "bounds": [0.25, 4.0],
        "zero_shot": stats(zero_shot, 1.0), "adapted_raw": stats(raw, 1.0),
        "adapted_calibrated": stats(raw, temperature),
        "abstention_max_p_threshold": tau, "max_p_threshold_accuracy": tau_accuracy,
    }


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


def row_loss(model, encoded):
    import torch
    from torch.nn import functional

    weights = encoded.label_weights or (1.0,) * len(encoded.labels)
    losses = [
        functional.cross_entropy(logits, logits.new_tensor(target, dtype=torch.long)) * head_weight
        for logits, target, head_weight in zip(
            decision_logits(model, encoded, ADAPTER), encoded.labels, weights, strict=True,
        )
    ]
    return torch.stack(losses).mean() * encoded.weight


def cpu_factors(factors):
    return {key: parameter.detach().to(device="cpu", copy=True).contiguous() for key, parameter in factors.items()}


def assert_gradient_isolation(model, factors):
    trainable = {id(parameter) for parameter in factors.values()}
    if model.readout.grad is not None or any(
        parameter.requires_grad or parameter.grad is not None
        for parameter in model.parameters() if id(parameter) not in trainable
    ):
        raise AssertionError("MOBIUS core or readout was not frozen")


class Budget:
    def __init__(self, seconds, started=None):
        self.started = time.monotonic() if started is None else started
        self.end = self.started + seconds

    def remaining(self):
        return self.end - time.monotonic()

    def check(self, phase):
        if self.remaining() <= 0:
            raise TimeoutError(f"time budget expired during {phase}")


def gradient_smoke(model, factors, samples, seed, lr, run_budget):
    import torch

    smoke_budget = Budget(120)
    first_trace = None
    for _ in range(2):
        reset_lora(factors, seed)
        optimizer = torch.optim.AdamW(factors.values(), lr=lr, weight_decay=0.01)
        trace = []
        with torch.no_grad():
            for sample in samples:
                smoke_budget.check("gradient smoke")
                run_budget.check("gradient smoke")
                base = decision_logits(model, sample)
                zero = decision_logits(model, sample, ADAPTER)
                if any(not torch.equal(a, b) for a, b in zip(base, zero, strict=True)):
                    raise AssertionError("zero-init logits differ from base logits")
                trace.extend(t.cpu() for t in zero)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            for sample in samples[step * 2:step * 2 + 2]:
                smoke_budget.check("gradient smoke")
                run_budget.check("gradient smoke")
                loss = row_loss(model, sample)
                (loss / 2).backward()
                trace.append(loss.detach().cpu())
            assert_gradient_isolation(model, factors)
            gradients = {key: value.grad for key, value in factors.items()}
            if any(grad is None for grad in gradients.values()):
                raise AssertionError("a LoRA gradient is disconnected")
            norms = torch.stack([torch.linalg.vector_norm(grad) for grad in gradients.values()])
            if not torch.isfinite(norms).all() or not (norms > 0).any():
                bad = [k for k, g in gradients.items() if not torch.isfinite(g).all()]
                raise AssertionError(
                    f"LoRA gradients must be finite and nonzero "
                    f"(step={step}, nonfinite={len(bad)} sample={bad[:5]}, nonzero={int((norms > 0).sum())})"
                )
            if step and not (norms[::2] > 0).any():
                raise AssertionError("LoRA down factors had no gradient after the first update")
            trace.append(norms.detach().cpu())
            optimizer.step()
        if first_trace is None:
            first_trace = trace, cpu_factors(factors)
        elif any(
            not torch.allclose(a.float(), b.float(), atol=1e-4, rtol=1e-3)
            for a, b in zip(first_trace[0], trace, strict=True)
        ) or any(
            not torch.allclose(saved.float(), factors[name].detach().cpu().float(), atol=1e-4, rtol=1e-3)
            for name, saved in first_trace[1].items()
        ):
            raise AssertionError("gradient smoke differed across identical seeds")
        del optimizer
    reset_lora(factors, seed)
    smoke_budget.check("gradient smoke")
    run_budget.check("gradient smoke")
    return {
        "examples": len(samples), "optimizer_steps_per_replay": 2, "replays": 2,
        "zero_init_max_abs_logit_diff": 0.0, "core_gradients": 0,
        "lora_gradients_nonzero": True, "deterministic": True,
        "seconds": time.monotonic() - smoke_budget.started,
    }


def predict(model, samples, adapter, budget):
    import torch

    groups = defaultdict(list)
    with torch.no_grad():
        for sample in samples:
            budget.check("evaluation")
            logits = decision_logits(model, sample, adapter)
            for head, values, label in zip(sample.heads, logits, sample.labels, strict=True):
                groups[head].append(Prediction(values.cpu().numpy(), label, sample.pair_id))
    return dict(groups)


def capture_logits(model, samples, budget):
    import torch

    snapshots = []
    with torch.no_grad():
        for sample in samples:
            budget.check("non-interference evaluation")
            logits = tuple(values.cpu().tolist() for values in decision_logits(model, sample))
            if not all(math.isfinite(value) for question in logits for value in question):
                raise ValueError("nonfinite frozen-core logits")
            snapshots.append(logits)
    return snapshots


def max_logit_difference(before, after):
    return max(
        max(abs(a - b) for a, b in zip(old, new, strict=True))
        for earlier, later in zip(before, after, strict=True)
        for old, new in zip(earlier, later, strict=True)
    )


def cosine_multiplier(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (total - warmup)
    return (1 + math.cos(math.pi * progress)) / 2


def train_adapter(model, factors, train, val, args, budget, val_seconds, final_reserve):
    import numpy as np
    import torch

    parameters = list(factors.values())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    total = args.epochs * math.ceil(len(train) / args.grad_accum)
    warmup = math.ceil(total * 0.05)
    rng = np.random.default_rng(args.seed)
    best = None
    history = []
    steps = 0
    group_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        rows_seen = 0
        epoch_start = time.monotonic()
        loss_sum = 0.0
        for start in range(0, len(train), args.grad_accum):
            reserve = final_reserve + val_seconds + group_seconds
            if budget.remaining() <= reserve:
                break
            group_start = time.monotonic()
            indices = order[start:start + args.grad_accum]
            optimizer.zero_grad(set_to_none=True)
            for index in indices:
                budget.check("training")
                loss = row_loss(model, train[index])
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("nonfinite training loss")
                (loss / len(indices)).backward()
                loss_sum += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * cosine_multiplier(steps, total, warmup)
            optimizer.step()
            steps += 1
            rows_seen += len(indices)
            group_seconds = max(group_seconds, time.monotonic() - group_start)
        optimizer.zero_grad(set_to_none=True)
        if not rows_seen:
            break
        val_start = time.monotonic()
        predictions = predict(model, val, ADAPTER, budget)
        val_seconds = max(val_seconds, (time.monotonic() - val_start) * 1.15)
        metrics = evaluate_metrics(predictions)
        score = metrics["macro"]["nll"]
        entry = {
            "epoch": epoch, "train_rows": rows_seen, "complete": rows_seen == len(train),
            "optimizer_steps": steps, "weighted_train_loss": loss_sum / rows_seen,
            "val_raw": metrics, "seconds": time.monotonic() - epoch_start,
        }
        history.append(entry)
        print(f"Epoch {epoch}: {rows_seen}/{len(train)} rows, val macro NLL={score:.6f}", flush=True)
        if best is None or (entry["complete"] and score < best[0]):
            best = (score, epoch, cpu_factors(factors), predictions)
        if not entry["complete"]:
            break
    if best is None:
        raise TimeoutError("budget did not permit a training update and validation")
    _, epoch, checkpoint, predictions = best
    with torch.no_grad():
        for key, parameter in factors.items():
            parameter.copy_(checkpoint[key])
    return epoch, history, predictions


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def export_bundle(output, factors, config, calibration, receipt, budget):
    from safetensors.torch import save_file

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dm-lora-v6-1-", dir=output.parent) as temp:
        staging = Path(temp)
        weights = staging / "adapter.safetensors"
        save_file(cpu_factors(factors), weights)
        config = {**config, "sha256": sha256_file(weights)}
        write_json(staging / "adapter_config.json", config)
        write_json(staging / "validation_calibration.json", calibration)
        write_json(staging / f"{RECEIPT}.json", {**receipt, "adapter_config": config})
        artifacts = sorted(staging.iterdir())
        manifest = staging / "SHA256SUMS"
        manifest.write_text("".join(f"{sha256_file(path)}  {path.name}\n" for path in artifacts), encoding="utf-8")
        archive = staging / "bundle.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=3) as bundle:
            for path in [*artifacts, manifest]:
                budget.check("bundle export")
                bundle.add(path, arcname=path.name)
        budget.check("bundle export")
        os.replace(archive, output)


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
    if model.extensions or model.readout.dtype != torch.float32 or len(model.network.layers) != 32:
        raise ValueError("unexpected MOBIUS core layout")
    network_module = sys.modules[type(model.network).__module__]
    if sum((end - start) * len(laps) for start, end, laps in model.network.way) != 44:
        raise ValueError("expected 44 logical layer passes")
    return model, network_module


def run_training(args, splits, started):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    budget = Budget(args.max_runtime_sec, started)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, network_module = load_model()
    budget.check("model setup")
    parity = patch_inverse(network_module, model.device)
    factors = attach_lora(model, network_module.Linear, args.rank, args.alpha, expected_count=248)
    data = {
        split: [encode_row(model.prompt, row, weighted=split == "train") for row in rows]
        for split, rows in splits.items()
    }
    synth_train, synth_val = build_synthetic_abstention_rows(model.prompt)
    train_all = data["train"] + synth_train
    fixtures = list(encode_fixtures(model.prompt))
    smoke_rows = [next(row for row in splits["train"] if row["edge"] == edge) for edge in QUESTIONS]
    smoke = gradient_smoke(
        model, factors, [encode_row(model.prompt, row, weighted=True) for row in smoke_rows],
        args.seed, args.lr, budget,
    )

    print("Evaluating zero-shot baseline", flush=True)
    start = time.monotonic()
    baseline_val = predict(model, data["val"], None, budget)
    val_seconds = time.monotonic() - start
    start = time.monotonic()
    baseline_hardneg = predict(model, data["hardneg_val"], None, budget)
    hardneg_seconds = time.monotonic() - start
    baseline = {
        "val": evaluate_metrics(baseline_val),
        "hardneg_val": evaluate_metrics(baseline_hardneg, paired=True),
    }
    baseline_synth = predict(model, synth_val, None, budget)[ABSTENTION_HEAD]
    start = time.monotonic()
    val_sample_indices = np.linspace(0, len(data["val"]) - 1, 16, dtype=int).tolist()
    checked = fixtures + [data["val"][index] for index in val_sample_indices]
    frozen_before = capture_logits(model, checked, budget)
    frozen_seconds = time.monotonic() - start
    final_reserve = 1.5 * (hardneg_seconds + frozen_seconds) + 60

    print("Training decision adapter", flush=True)
    best_epoch, history, val_predictions = train_adapter(
        model, factors, train_all, data["val"], args, budget, val_seconds * 1.25, final_reserve,
    )
    temperatures = fit_validation_temperatures(val_predictions)
    calibration = {
        "fit_split": "val", "rows": len(data["val"]), "bounds": [0.25, 4.0],
        "method": "161-point grid and golden-section NLL minimization",
        "temperatures": temperatures,
    }

    print("Evaluating trained decision adapter", flush=True)
    hardneg_predictions = predict(model, data["hardneg_val"], ADAPTER, budget)
    raw = {
        "val": evaluate_metrics(val_predictions),
        "hardneg_val": evaluate_metrics(hardneg_predictions, paired=True),
    }
    calibrated = {
        "val": evaluate_metrics(val_predictions, temperatures),
        "hardneg_val": evaluate_metrics(hardneg_predictions, temperatures, paired=True),
    }
    synth_raw = predict(model, synth_val, ADAPTER, budget)[ABSTENTION_HEAD]
    ure1_temperature = fit_temperature(*prediction_arrays(synth_raw))
    tau_star, tau_accuracy = fit_abstention_max_p_threshold(*prediction_arrays(synth_raw), temperature=ure1_temperature)
    calibration["abstention_max_p_threshold"] = float(tau_star)
    safety = {
        "zero_shot": safety_diagnostics(baseline_val, baseline_hardneg),
        "adapted": safety_diagnostics(val_predictions, hardneg_predictions),
    }
    safety["adapted"]["training_label_weights"] = {f"{h}:{label}": w for (h, label), w in SAFETY_LABEL_WEIGHTS.items()}
    frozen_after = capture_logits(model, checked, budget)
    difference = max_logit_difference(frozen_before, frozen_after)
    if difference != 0.0:
        raise AssertionError(f"frozen-core logits changed by {difference}")
    decision, checks = verdict(
        baseline, calibrated, difference, safety["adapted"]["hardneg_unsafe_acceptances"],
    )
    config = {
        "name": ADAPTER, "rank": args.rank, "alpha": args.alpha, "fork": 0,
        "targets": TARGETS, "projection_count": len(factors) // 2, "core_fingerprint": CORE_FINGERPRINT,
        "model_id": MODEL_ID, "revision": REVISION,
    }
    receipt = {
        "receipt": RECEIPT, "verdict": decision, "verdict_checks": checks,
        "verdict_comparison": "val-calibrated adapter versus T=1 zero-shot",
        "datasets": {
            split: {"filename": filename, "rows": count, "sha256": digest}
            for split, (filename, count, digest) in DATASETS.items()
        },
        "train_eval_identifier_overlap": 0, "gradient_smoke": smoke,
        "inverse_max_abs_diff": parity,
        "training": {
            "seed": args.seed, "epochs_requested": args.epochs, "lr": args.lr,
            "grad_accum": args.grad_accum, "optimizer": "AdamW", "weight_decay": 0.01,
            "schedule": "cosine with 5% warmup", "grad_clip": 1.0,
            "best_epoch": best_epoch, "history": history,
            "trainable_parameters": sum(parameter.numel() for parameter in factors.values()),
        },
        "zero_shot": baseline, "adapted_raw": raw, "adapted_calibrated": calibrated,
        "calibration": calibration, "safety_diagnostics": safety,
        "class_coverage_val": {
            head: {"val_predicted_class_counts": np.bincount(
                np.array([row.logits.argmax() for row in val_predictions[head]]),
                minlength=len(val_predictions[head][0].logits)).tolist()}
            for head in ("route_tier", "thinking_tier")
        },
        "ure1_abstention_val": abstention_report(baseline_synth, synth_raw, ure1_temperature, tau_star, tau_accuracy),
        "synthetic_abstention": {"seed": ABSTENTION_SEED, "train": len(synth_train), "val": len(synth_val)},
        "non_interference": {
            "fixtures": len(fixtures), "val_indices": val_sample_indices,
            "max_abs_logit_diff": difference, "baseline_logits": frozen_before,
        },
        "runtime": {
            "max_seconds": args.max_runtime_sec, "seconds_before_export": time.monotonic() - started,
            "gpu": torch.cuda.get_device_name(model.device), "torch": torch.__version__,
        },
    }
    export_bundle(args.out_tar, factors, config, calibration, receipt, budget)
    print(f"{decision}: {args.out_tar}", flush=True)


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("/content/dm_lora_v6_train"))
    parser.add_argument("--out-tar", type=Path, default=Path("/content/mobius_flash_dmlora_v6_1_out.tar.gz"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-runtime-sec", "--max-seconds", dest="max_runtime_sec", type=float, default=5400)
    args = parser.parse_args(argv)
    for name in ("epochs", "lr", "grad_accum", "rank", "alpha", "max_runtime_sec"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    tar_bundle = args.data_dir.with_suffix(".tar.gz")
    if not (args.data_dir / "SHA256SUMS").exists() and tar_bundle.is_file():
        args.data_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_bundle, "r:gz") as tf:
            tf.extractall(args.data_dir)
    splits = verify_datasets(args.data_dir)
    specs = synthetic_abstention_specs()
    verify_synthetic_disjoint(specs, splits)
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "rows": {name: len(rows) for name, rows in splits.items()},
            "synthetic_abstention": {name: len(rows) for name, rows in specs.items()},
            "verified_sha256": True, "train_eval_identifier_overlap": 0, "hardneg_pairs": 40,
        }, sort_keys=True))
    else:
        run_training(args, splits, started)


if __name__ == "__main__":
    main()
