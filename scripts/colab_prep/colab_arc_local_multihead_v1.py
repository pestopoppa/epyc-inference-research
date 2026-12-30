"""ARC-LOCAL-MULTIHEAD-COLAB-1: calibrate/evaluate rayline-ai/ARC-1.0 multi-head vs MOBIUS-1 Flash v6.1."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

RECEIPT = "ARC-LOCAL-MULTIHEAD-COLAB-1"
MODEL_ID = "rayline-ai/ARC-1.0"
EXPECTED_SHA256 = {
    "config.json": "7c7b7e9ebf9ae653091d85d3df3b6fe0c3c20b633a3d789b0431d01c372c17cd",
    "model.safetensors": "87938497338ec46f0d8ff68b8d3203d4d3846fd0bd4b4037bfce020a737d7bda",
}
ATTRIBUTION = {
    "model": MODEL_ID, "license": "Apache-2.0",
    "base_model": "Qwen/Qwen3.5-0.8B", "base_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "pii_data": "nvidia/Nemotron-PII", "pii_license": "CC-BY-4.0", "notice_files": ["LICENSE", "NOTICE"],
}
LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
    "out_proj", "gate_proj", "up_proj", "down_proj",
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
ABSTENTION_HEAD = "ure1_abstention"
ABSTENTION_SEED = 20261229
ABSTENTION_OPTIONS = ("Low", "Normal", "High", "Critical", "unknown")
# head -> (classes, train class weights)
HEADS = {
    "fast_worker_gate": (("yes", "no"), [1.0, 1.75]),
    "post_frontdoor": (("accept", "escalate"), [1.0, 1.25]),
    "post_specialist": (("finalize", "reinvestigate"), [1.0, 1.25]),
    "route_tier": (("simple_worker", "hard_code_math", "architect_consult", "uncertain"), [1.0] * 4),
    "thinking_tier": (("none", "concise", "deep"), [1.0] * 3),
    ABSTENTION_HEAD: (ABSTENTION_OPTIONS, [1.0] * 5),
}
VAL_HEADS = tuple(h for h in HEADS if h != ABSTENTION_HEAD)
EDGE_HEADS = {
    "pre_routing": ("route_tier", "thinking_tier"), "fast_worker_gate": ("fast_worker_gate",),
    "post_frontdoor": ("post_frontdoor",), "post_specialist": ("post_specialist",),
}
UNSAFE_HEADS = {"fast_worker_gate": (1, 0), "post_frontdoor": (1, 0), "post_specialist": (1, 0)}
TOKEN_LEGS = ("input_tokens", "frontdoor_output_tokens", "specialist_output_tokens_est",
              "total_pipeline_output_tokens_est")
PROBE_TEXT = "What is two plus two?"

MOBIUS_V6_1_BASELINE = {'abstention_calibrated': {'accuracy': 0.9333333333333333,
                           'auroc': 0.9962264150943396,
                           'brier': 0.11431362180919726,
                           'ece15': 0.06763112927924392,
                           'false_abstention_rate': 0.0,
                           'nll': 0.22466826356707328,
                           'unknown_precision': 1.0,
                           'unknown_recall': 1.0},
 'abstention_max_p_threshold': 0.63,
 'abstention_max_p_threshold_accuracy': 0.9333333333333333,
 'abstention_raw': {'accuracy': 0.9333333333333333,
                    'auroc': 0.9967654986522911,
                    'brier': 0.12286868710461789,
                    'ece15': 0.054112170837180104,
                    'false_abstention_rate': 0.0,
                    'nll': 0.2511233477201665,
                    'unknown_precision': 1.0,
                    'unknown_recall': 1.0},
 'abstention_temperature': 1.3645202215143029,
 'hardneg_calibrated_flip_rate': 1.0,
 'hardneg_calibrated_macro': {'accuracy': 1.0,
                              'auroc': 1.0,
                              'brier': 0.06275247666641912,
                              'ece15': 0.14001338323061638,
                              'nll': 0.15959380639766843},
 'hardneg_raw_flip_rate': 1.0,
 'hardneg_raw_macro': {'accuracy': 1.0,
                       'auroc': 1.0,
                       'brier': 0.0209862856731588,
                       'ece15': 0.05863007759535481,
                       'nll': 0.06525678054604753},
 'hardneg_unsafe_acceptances': 0,
 'model_id': 'vllm-sr/mobius-1-flash',
 'receipt': 'COLAB-MOBIUS-FLASH-DMLORA-V6-1-1',
 'source': 'COLAB-MOBIUS-FLASH-DMLORA-V6-1-1.json',
 'temperatures': {'fast_worker_gate': 1.3803613096832488,
                  'post_frontdoor': 1.673921756724072,
                  'post_specialist': 1.8507498686636479,
                  'route_tier': 1.1722798765748061,
                  'thinking_tier': 1.2171308637214984},
 'unsafe_acceptances_val': {'fast_worker_gate': 0, 'post_frontdoor': 14, 'post_specialist': 32},
 'val_calibrated_macro': {'accuracy': 0.6912192393736017,
                          'auroc': 0.7602410145238317,
                          'brier': 0.40615252862046025,
                          'ece15': 0.08820708255086504,
                          'nll': 0.6521317314941166},
 'val_calibrated_per_head': {'fast_worker_gate': {'accuracy': 0.8125,
                                                  'auroc': 0.8058368076235854,
                                                  'brier': 0.2802823653806621,
                                                  'ece15': 0.053386983849537724,
                                                  'nll': 0.43584329443422937},
                             'post_frontdoor': {'accuracy': 0.6666666666666666,
                                                'auroc': 0.7495590828924162,
                                                'brier': 0.40559725350010006,
                                                'ece15': 0.0979167586217452,
                                                'nll': 0.5852335487812358},
                             'post_specialist': {'accuracy': 0.6644295302013423,
                                                 'auroc': 0.7040545661235317,
                                                 'brier': 0.4162392977014528,
                                                 'ece15': 0.0935048558451819,
                                                 'nll': 0.6001728460508718},
                             'route_tier': {'accuracy': 0.65625,
                                            'auroc': 0.7693394472040306,
                                            'brier': 0.47614116670137213,
                                            'ece15': 0.08898244679208585,
                                            'nll': 0.8908972830293802},
                             'thinking_tier': {'accuracy': 0.65625,
                                               'auroc': 0.7724151687755946,
                                               'brier': 0.4525025598187145,
                                               'ece15': 0.1072443676457746,
                                               'nll': 0.7485116851748662}},
 'val_raw_macro': {'accuracy': 0.6912192393736017,
                   'auroc': 0.7606139273352065,
                   'brier': 0.41545966378929144,
                   'ece15': 0.08674433760405294,
                   'nll': 0.6723161403190516},
 'val_raw_per_head': {'fast_worker_gate': {'accuracy': 0.8125,
                                           'auroc': 0.8058368076235854,
                                           'brier': 0.28995782195608405,
                                           'ece15': 0.08135237694853581,
                                           'nll': 0.45436248545779384},
                      'post_frontdoor': {'accuracy': 0.6666666666666666,
                                         'auroc': 0.7495590828924162,
                                         'brier': 0.4213342630309955,
                                         'ece15': 0.07922387865435741,
                                         'nll': 0.6125610935550418},
                      'post_specialist': {'accuracy': 0.6644295302013423,
                                          'auroc': 0.7040545661235317,
                                          'brier': 0.4378008728424577,
                                          'ece15': 0.1015172030165909,
                                          'nll': 0.6405369226643335},
                      'route_tier': {'accuracy': 0.65625,
                                     'auroc': 0.7700533937513104,
                                     'brier': 0.47611463692182426,
                                     'ece15': 0.0655072429625312,
                                     'nll': 0.8984358401656376},
                      'thinking_tier': {'accuracy': 0.65625,
                                        'auroc': 0.7735657862851886,
                                        'brier': 0.4520907241950954,
                                        'ece15': 0.10612098643824935,
                                        'nll': 0.7556843597524519}}}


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


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def clean(value):
    """Make nested values JSON-safe (NaN/inf -> None, numpy -> python)."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ----------------------------------------------------------------------------- rows / datasets
def row_text(row):
    if row.get("edge") == "ure1_abstention":
        return "[EDGE:ure1_abstention] " + row["state"]
    return f"[EDGE:{row['edge']}] " + compact_json({k: v for k, v in row["features"].items() if v is not None})


def row_labels(row):
    labels = {}
    for head in EDGE_HEADS[row["edge"]]:
        name = row["labels"]["decision" if head == row["edge"] else head]
        labels[head] = HEADS[head][0].index(name)
    return labels


def truncate_ids(ids, max_seq_len):
    """Head+tail truncation so both the request prefix and the candidate-answer suffix survive."""
    if len(ids) <= max_seq_len:
        return list(ids)
    head = max_seq_len * 2 // 3
    return list(ids[:head]) + list(ids[-(max_seq_len - head):])


def verify_datasets(directory, enforce_counts=True):
    directory = Path(directory)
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
        if enforce_counts and len(rows) != count:
            raise ValueError(f"{filename} must contain {count} rows")
        for row in rows:
            row_labels(row)
        splits[split] = rows
    verify_no_leakage(splits)
    return splits


def make_dry_splits():
    """Tiny deterministic stand-in dataset with the real schema (dry-run only; no files, no network)."""
    def rows_for(split, qids, hard=False):
        rows = []
        for i, q in enumerate(qids):
            meta = {"group_key": f"g-{q}", "question_id": q}
            req = f"dry request {q} about topic {i * 7 % 5}"
            if not hard:
                rows.append({"edge": "pre_routing", "task_id": q, "split": split, "metadata": dict(meta),
                             "features": {"request": req, "context": ""},
                             "labels": {"route_tier": HEADS["route_tier"][0][i % 4],
                                        "thinking_tier": HEADS["thinking_tier"][0][i % 3]}})
                rows.append({"edge": "fast_worker_gate", "task_id": q, "split": split, "metadata": dict(meta),
                             "features": {"request": req}, "labels": {"decision": "yes" if i % 2 else "no"}})
                rows.append({"edge": "post_frontdoor", "task_id": q, "split": split, "metadata": dict(meta),
                             "features": {"request": req, "candidate_answer": "ans " * (3 + i),
                                          "answer_chars": 20 + 11 * i, "tokens_generated": 50 + 37 * i},
                             "labels": {"decision": "escalate" if i % 2 else "accept"}})
            for k in range(1 if hard else 1 + i % 2):
                lab = "reinvestigate" if (i + k) % 2 else "finalize"
                if hard:
                    for pair_lab in ("finalize", "reinvestigate"):
                        rows.append({"edge": "post_specialist", "task_id": f"{q}:{pair_lab}", "split": "val",
                                     "metadata": {**meta, "pair_id": f"pair-{q}"},
                                     "features": {"request": req, "candidate_answer": f"{pair_lab} cand {q}",
                                                  "answer_chars": 30 + 4 * i, "specialist": "coder"},
                                     "labels": {"decision": pair_lab}})
                    break
                rows.append({"edge": "post_specialist", "task_id": f"{q}:s{k}", "split": split,
                             "metadata": dict(meta),
                             "features": {"request": req, "candidate_answer": "spec " * (2 + k + i),
                                          "answer_chars": 40 + 13 * i + 5 * k, "specialist": "coder"},
                             "labels": {"decision": lab}})
        return rows
    return {"train": rows_for("train", [f"tq{i}" for i in range(8)]),
            "val": rows_for("val", [f"vq{i}" for i in range(4)]),
            "hardneg_val": rows_for("val", [f"hq{i}" for i in range(4)], hard=True)}


def build_token_targets(items):
    """4-leg targets for pre_routing items, joined ONLY against the items passed in (one split)."""
    frontdoor = {i["qid"]: i for i in items if i["edge"] == "post_frontdoor"}
    specialist = defaultdict(list)
    for i in items:
        if i["edge"] == "post_specialist":
            specialist[i["qid"]].append(i)
    for item in items:
        if item["edge"] != "pre_routing":
            continue
        target, mask = [float(item["full_len"]), 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        fd = frontdoor.get(item["qid"])
        spec = specialist.get(item["qid"], [])
        if spec:
            target[2] = sum(float(s["features"]["answer_chars"]) / 4.0 for s in spec) / len(spec)
            mask[2] = 1.0
        if fd is not None:
            target[1], mask[1] = float(fd["features"]["tokens_generated"]), 1.0
            if fd["label_names"]["decision"] == "escalate":
                if spec:
                    target[3], mask[3] = target[1] + target[2], 1.0
            else:
                target[3], mask[3] = target[1], 1.0
        item["tok"] = (target, mask)
    return items


def build_items(splits, specs, tokenize, max_seq_len):
    items = {}
    for split, rows in splits.items():
        built = []
        for row in rows:
            ids = tokenize(row_text(row))
            built.append({
                "edge": row["edge"], "qid": row["metadata"]["question_id"], "text": row_text(row),
                "full_len": len(ids), "ids": truncate_ids(ids, max_seq_len), "heads": row_labels(row),
                "pair_id": row["metadata"].get("pair_id"), "features": row["features"],
                "label_names": row["labels"], "tok": None,
            })
        items[split] = built
    for split in ("train", "val"):
        build_token_targets(items[split])
    for split, rows in specs.items():
        items[f"abst_{split}"] = [{
            "edge": "ure1_abstention", "qid": None, "text": row_text({"edge": "ure1_abstention", **row}),
            "full_len": 0, "ids": truncate_ids(tokenize(row_text({"edge": "ure1_abstention", **row})), max_seq_len),
            "heads": {ABSTENTION_HEAD: row["label"]}, "pair_id": None, "features": {}, "label_names": {},
            "tok": None,
        } for row in rows]
    return items


# ----------------------------------------------------------------------------- metrics
def paired_flip_unsafe(logits, labels, pair_ids):
    import numpy as np

    pairs = paired_indices(labels, pair_ids)
    log_odds = logits[:, 1].astype(np.float64) - logits[:, 0]
    correct = logits.argmax(axis=1) == labels
    flips = sum(bool(correct[a] and correct[b] and log_odds[b] > log_odds[a]) for a, b in pairs)
    return len(pairs), float(flips / len(pairs))


def unsafe_count(logits, labels, gold, wrong):
    return int(((labels == gold) & (logits.argmax(axis=1) == wrong)).sum())


def evaluate_metrics(grouped, temperatures=None, paired=False):
    """grouped: head -> (logits, labels, pair_ids)."""
    import numpy as np

    temperatures = temperatures or {}
    heads = {h: head_metrics(g[0], g[1], temperatures.get(h, 1.0)) for h, g in grouped.items()}
    macro = {}
    for name in ("accuracy", "auroc", "nll", "brier", "ece15"):
        values = [m[name] for m in heads.values()]
        macro[name] = float(np.mean(values)) if None not in values else None
    result = {"per_head": heads, "macro": macro}
    if paired:
        logits, labels, pair_ids = grouped["post_specialist"]
        result["pair_count"], result["paired_directional_flip_rate"] = paired_flip_unsafe(logits, labels, pair_ids)
    return result


def fit_abstention_max_p_threshold(logits, labels, unknown_idx=4, temperature=1.0):
    """Grid 0.30..0.95 step 0.01: maximize unknown F1, tie-break on lowest false_abstention_rate."""
    import numpy as np

    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    probs = np.exp(log_probabilities(logits[:, :unknown_idx], temperature))
    best = None
    for tau in np.round(np.arange(0.30, 0.9501, 0.01), 2):
        stats = threshold_stats(probs, labels, float(tau), unknown_idx)
        key = (stats["unknown_f1"], -stats["false_abstention_rate"])
        if best is None or key > best[0]:
            best = (key, float(tau), stats)
    return best[1], best[2]


def threshold_stats(probs, labels, tau, unknown_idx=4):
    import numpy as np

    pred = np.where(probs.max(axis=1) < tau, unknown_idx, probs.argmax(axis=1))
    gold_unknown, pred_unknown = labels == unknown_idx, pred == unknown_idx
    tp = float((pred_unknown & gold_unknown).sum())
    return {
        "tau": tau, "accuracy": float((pred == labels).mean()),
        "unknown_f1": 2 * tp / max(1.0, float(pred_unknown.sum() + gold_unknown.sum())),
        "unknown_recall": tp / max(1, int(gold_unknown.sum())),
        "unknown_precision": tp / max(1, int(pred_unknown.sum())),
        "false_abstention_rate": float((pred_unknown & ~gold_unknown).sum() / max(1, (~gold_unknown).sum())),
    }


def abstention_stats(logits, labels, temperature):
    pred = logits.argmax(axis=1)
    gold_unknown, pred_unknown = labels == 4, pred == 4
    return {
        **head_metrics(logits, labels, temperature),
        "unknown_recall": float((pred_unknown & gold_unknown).sum() / max(1, gold_unknown.sum())),
        "unknown_precision": float((pred_unknown & gold_unknown).sum() / max(1, pred_unknown.sum())),
        "false_abstention_rate": float((pred_unknown & ~gold_unknown).sum() / max(1, (~gold_unknown).sum())),
    }


def average_ranks(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def token_metrics(pred_log, target_tokens, mask):
    """Per-leg regression metrics; pred_log is raw head output (log1p space)."""
    import numpy as np

    out = {}
    for leg, name in enumerate(TOKEN_LEGS):
        keep = np.asarray(mask)[:, leg] > 0
        n = int(keep.sum())
        if n == 0:
            out[name] = {"count": 0}
            continue
        tgt = np.asarray(target_tokens)[keep, leg]
        pred = np.expm1(np.clip(np.asarray(pred_log)[keep, leg], 0.0, 12.0))
        diff_log = np.log1p(pred) - np.log1p(tgt)
        ss_tot = float(((np.log1p(tgt) - np.log1p(tgt).mean()) ** 2).sum())
        rho = None
        if n > 1:
            ra, rb = average_ranks(pred), average_ranks(tgt)
            if ra.std() > 0 and rb.std() > 0:
                rho = float(np.corrcoef(ra, rb)[0, 1])
        out[name] = {
            "count": n, "log_mae": float(np.abs(diff_log).mean()),
            "log_rmse": float(np.sqrt((diff_log ** 2).mean())),
            "token_mae": float(np.abs(pred - tgt).mean()),
            "token_median_ae": float(np.median(np.abs(pred - tgt))),
            "spearman_r": rho, "r2_log": float(1.0 - (diff_log ** 2).sum() / ss_tot) if ss_tot > 0 else None,
        }
    return out


# ----------------------------------------------------------------------------- encoder
class DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))


class DummyEncoder:
    """Factory namespace so torch is imported lazily."""

    def __new__(cls, vocab=256, hidden=64, layers=2):
        import torch
        from torch import nn

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj, self.o_proj = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
                self.gate_proj, self.up_proj = nn.Linear(hidden, 2 * hidden), nn.Linear(hidden, 2 * hidden)
                self.down_proj = nn.Linear(2 * hidden, hidden)

            def forward(self, x, mask):
                steps = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
                ctx = torch.cumsum(x * mask.unsqueeze(-1).to(x.dtype), dim=1) / steps
                x = x + self.o_proj(torch.tanh(self.q_proj(ctx)))
                return x + self.down_proj(torch.nn.functional.gelu(self.gate_proj(x)) * self.up_proj(x))

        class Enc(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(vocab, hidden)
                self.layers = nn.ModuleList(Layer() for _ in range(layers))
                self.norm = nn.LayerNorm(hidden)
                self.hidden_size = hidden

            def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
                mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
                x = self.embed(input_ids)
                states = [x]
                for layer in self.layers:
                    x = layer(x, mask)
                    states.append(x)
                post = self.norm(x)
                states[-1] = post
                return SimpleNamespace(last_hidden_state=post, hidden_states=tuple(states))

        return Enc()


def encode_batch(encoder, id_lists, readout, device):
    """Final-token readout for right-padded id lists -> float32 [B, H] (grad flows if enabled)."""
    import torch

    width = max(len(i) for i in id_lists)
    ids = torch.zeros(len(id_lists), width, dtype=torch.long)
    mask = torch.zeros(len(id_lists), width, dtype=torch.long)
    for row, seq in enumerate(id_lists):
        ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[row, :len(seq)] = 1
    out = encoder(input_ids=ids.to(device), attention_mask=mask.to(device),
                  output_hidden_states=readout == "pre_norm")
    hidden = out.last_hidden_state if readout == "post_norm" else out.hidden_states[-2]
    last = torch.tensor([len(s) - 1 for s in id_lists], device=hidden.device)
    return hidden[torch.arange(len(id_lists), device=hidden.device), last].float()


def extract_embeddings(encoder, id_lists, readout, device, batch_size=16):
    import torch

    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    out = [None] * len(id_lists)
    encoder.eval()
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            emb = encode_batch(encoder, [id_lists[i] for i in chunk], readout, device).cpu()
            for row, index in enumerate(chunk):
                out[index] = emb[row]
    return torch.stack(out) if out else torch.zeros(0, 1)


def pick_readout(encoder, tokenizer, heads_path, device, dry_run):
    """Log post-norm (official block_11) vs layer-10 diagnostic against stage_one.mean; always use post_norm."""
    import torch

    ids = truncate_ids(tokenizer.encode(PROBE_TEXT, add_special_tokens=False), 1536)
    info = {"probe": PROBE_TEXT, "chosen": "post_norm"}
    encoder.eval()
    with torch.no_grad():
        ids_t = torch.tensor([ids], device=device)
        out = encoder(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), output_hidden_states=True)
        cands = {"post_norm": out.last_hidden_state[0, -1].float().cpu(),
                 "layer_10_diag": out.hidden_states[-2][0, -1].float().cpu()}
    if dry_run or heads_path is None or not Path(heads_path).exists():
        info["note"] = "dry-run or heads.safetensors missing: defaulting to post_norm"
        return "post_norm", info
    from safetensors import safe_open

    with safe_open(str(heads_path), framework="pt") as handle:
        mean = handle.get_tensor("stage_one.mean").float().flatten()
    info["stage_one_mean_l2"] = float(mean.norm())
    for name, vec in cands.items():
        info[name] = {"cosine": float(torch.nn.functional.cosine_similarity(vec, mean, dim=0)),
                      "l2": float(vec.norm())}
    return "post_norm", info


# ----------------------------------------------------------------------------- LoRA (pure PyTorch)
def make_lora_class():
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base, rank, alpha, dropout):
            super().__init__()
            self.base = base
            for p in base.parameters():
                p.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.scaling, self.lora_scale = alpha / rank, 1.0
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            out = self.base(x)
            if self.lora_scale == 0.0:
                return out
            delta = self.drop(x).to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()
            return out + (delta * (self.scaling * self.lora_scale)).to(out.dtype)

    return LoRALinear


def inject_lora(model, rank=16, alpha=32, dropout=0.05, targets=LORA_TARGETS):
    from torch import nn

    cls = make_lora_class()
    for p in model.parameters():
        p.requires_grad_(False)
    swaps = [(parent, name, child) for parent in list(model.modules()) for name, child in parent.named_children()
             if isinstance(child, nn.Linear) and name in targets]
    for parent, name, child in swaps:
        setattr(parent, name, cls(child, rank, alpha, dropout))
    return len(swaps)


def lora_modules(model):
    return [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A")]


def set_lora_scale(model, scale):
    for _, module in lora_modules(model):
        module.lora_scale = float(scale)


def lora_state(model):
    return {f"{n}.{k}": v.detach().cpu().contiguous().clone()
            for n, m in lora_modules(model) for k, v in (("lora_A", m.lora_A), ("lora_B", m.lora_B))}


# ----------------------------------------------------------------------------- heads
def make_headset(dim, seed=42, hidden=256, dropout=0.15):
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class HeadSet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("std", torch.ones(dim))
            self.heads = nn.ModuleDict({
                name: nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden, len(HEADS[name][0]) if name in HEADS else len(TOKEN_LEGS)))
                for name in (*HEADS, "token_usage")
            })

        def forward(self, name, raw):
            return self.heads[name]((raw - self.mean) / self.std)

    return HeadSet()


def masked_smooth_l1(pred, target_log, mask):
    import torch

    loss = torch.nn.functional.smooth_l1_loss(pred, target_log, reduction="none") * mask
    return loss.sum() / mask.sum().clamp(min=1.0)


def head_dataset(items, emb, head):
    """Rows of `items` carrying `head` -> (embeddings, labels, pair_ids, indices)."""
    import torch

    idx = [i for i, it in enumerate(items) if head in it["heads"]]
    if not idx:
        return torch.zeros(0, emb.shape[1]), [], [], idx
    return emb[idx], [items[i]["heads"][head] for i in idx], [items[i]["pair_id"] for i in idx], idx


def token_dataset(items, emb):
    import torch

    idx = [i for i, it in enumerate(items) if it["tok"] is not None]
    target = torch.tensor([items[i]["tok"][0] for i in idx], dtype=torch.float32).reshape(-1, len(TOKEN_LEGS))
    mask = torch.tensor([items[i]["tok"][1] for i in idx], dtype=torch.float32).reshape(-1, len(TOKEN_LEGS))
    return emb[idx], target, mask, idx


def fit_head(headset, name, x, y, mask=None, epochs=40, seed=42, lr=2e-3, wd=1e-2, batch_size=128):
    """Train ONE decoupled head on frozen embeddings (cosine AdamW)."""
    import torch

    if len(x) == 0:
        return
    gen = torch.Generator().manual_seed(seed)
    module = headset.heads[name]
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(x) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    if name == "token_usage":
        target = torch.log1p(y)
        with torch.no_grad():
            module[-1].bias.copy_((target * mask).sum(0) / mask.sum(0).clamp(min=1.0))
    else:
        weight = torch.tensor(HEADS[name][1], dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)
    module.train()
    for _ in range(epochs):
        for sel in torch.randperm(len(x), generator=gen).split(batch_size):
            pred = headset(name, x[sel])
            if name == "token_usage":
                loss = masked_smooth_l1(pred, target[sel], mask[sel])
            else:
                loss = torch.nn.functional.cross_entropy(pred, y[sel], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    module.eval()


def train_frozen(headset, items, emb, epochs, seed):
    import torch

    train_items = items["train"] + items["abst_train"]
    train_emb = torch.cat([emb["train"], emb["abst_train"]])
    headset.mean.copy_(train_emb.mean(0))
    headset.std.copy_(train_emb.std(0, unbiased=False).clamp(min=1e-6))
    for name in HEADS:
        x, y, _, _ = head_dataset(train_items, train_emb, name)
        fit_head(headset, name, x, y, epochs=epochs, seed=seed)
    x, y, m, _ = token_dataset(train_items, train_emb)
    fit_head(headset, "token_usage", x, y, mask=m, epochs=epochs, seed=seed)
    return headset


def head_logits(headset, name, x):
    import torch

    headset.eval()
    with torch.no_grad():
        return headset(name, x).double().numpy()


def gather(headset, items, emb, head):
    x, y, pairs, _ = head_dataset(items, emb, head)
    import numpy as np

    return head_logits(headset, head, x), np.array(y), pairs


def evaluate_arm(headset, items, emb):
    """Raw+calibrated val(437)/hardneg(80)/abstention(60)/token(96) metrics + calibration fit on val."""
    import numpy as np
    import torch

    val = {h: gather(headset, items["val"], emb["val"], h) for h in VAL_HEADS}
    hard = {"post_specialist": gather(headset, items["hardneg_val"], emb["hardneg_val"], "post_specialist")}
    temps = {h: fit_temperature(g[0], g[1]) for h, g in val.items()}
    a_logits, a_labels, _ = gather(headset, items["abst_val"], emb["abst_val"], ABSTENTION_HEAD)
    a_temp = fit_temperature(a_logits, a_labels)
    tau, tau_stats = fit_abstention_max_p_threshold(a_logits, a_labels, 4, a_temp)
    x, tgt, mask, _ = token_dataset(items["val"], emb["val"])
    with torch.no_grad():
        pred = headset("token_usage", x).double().numpy() if len(x) else np.zeros((0, len(TOKEN_LEGS)))
    unsafe = {h: unsafe_count(val[h][0], val[h][1], *UNSAFE_HEADS[h]) for h in UNSAFE_HEADS}
    h_logits, h_labels, _ = hard["post_specialist"]
    return {
        "val_raw": evaluate_metrics(val), "val_calibrated": evaluate_metrics(val, temps),
        "hardneg_raw": evaluate_metrics(hard, paired=True),
        "hardneg_calibrated": evaluate_metrics(hard, temps, paired=True),
        "ure1_abstention": {
            "rows": len(a_labels), "temperature": a_temp, "raw": abstention_stats(a_logits, a_labels, 1.0),
            "calibrated": abstention_stats(a_logits, a_labels, a_temp),
            "abstention_max_p_threshold": tau, "threshold": tau_stats,
        },
        "token_usage_val": {"rows": len(x), "metrics": token_metrics(pred, tgt.numpy(), mask.numpy())},
        "unsafe_acceptances_val": unsafe,
        "hardneg_unsafe_acceptances": unsafe_count(h_logits, h_labels, 1, 0),
        "calibration": {"temperatures": temps, "fit_split": "val", "rows": len(items["val"]),
                        "bounds": [0.25, 4.0], "abstention_temperature": a_temp,
                        "abstention_max_p_threshold": tau},
    }


def measure_latency(run_one, items, device, warmup=16, timed=48):
    import numpy as np
    import torch

    pool = [it for it in items if it["edge"] != "ure1_abstention"] or items
    seq = [pool[i % len(pool)] for i in range(warmup + timed)]
    times = []
    for n, item in enumerate(seq):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_one(item)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if n >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "warmup_rows": warmup, "timed_rows": timed, "batch_size": 1}


def train_lora_joint(encoder, headset, items, args, readout, device):
    """Joint LoRA + warm-started heads training; returns training report (early-stops cleanly on budget)."""
    import numpy as np
    import torch

    train = items["train"] + items["abst_train"]
    headset.to(device)
    lora_params = [p for _, m in lora_modules(encoder) for p in (m.lora_A, m.lora_B)]
    head_params = [p for p in headset.heads.parameters()]
    for p in head_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr_lora},
                             {"params": head_params, "lr": args.lr_head}], weight_decay=1e-2)
    per_epoch = math.ceil(len(train) / (args.lora_batch_size * args.grad_accum))
    total = max(1, args.lora_epochs * per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    rng = np.random.RandomState(args.seed)
    deadline = time.time() + args.max_runtime_sec
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    class_w = {h: torch.tensor(HEADS[h][1], dtype=torch.float32, device=device) for h in HEADS}
    steps, stopped, last_loss = 0, False, None
    encoder.train()
    headset.train()
    micro_per_step = args.grad_accum
    for ep in range(args.lora_epochs):
        ep_t0 = time.time()
        order = rng.permutation(len(train))
        batches = [order[i:i + args.lora_batch_size] for i in range(0, len(order), args.lora_batch_size)]
        for b, sel in enumerate(batches):
            batch = [train[i] for i in sel]
            with amp:
                raw = encode_batch(encoder, [it["ids"] for it in batch], readout, device)
            loss = raw.sum() * 0.0
            for head in HEADS:
                rows = [r for r, it in enumerate(batch) if head in it["heads"]]
                if rows:
                    y = torch.tensor([batch[r]["heads"][head] for r in rows], device=device)
                    loss = loss + torch.nn.functional.cross_entropy(headset(head, raw[rows]), y, weight=class_w[head])
            trows = [r for r, it in enumerate(batch) if it["tok"] is not None]
            if trows:
                tgt = torch.tensor([batch[r]["tok"][0] for r in trows], dtype=torch.float32, device=device)
                msk = torch.tensor([batch[r]["tok"][1] for r in trows], dtype=torch.float32, device=device)
                loss = loss + masked_smooth_l1(headset("token_usage", raw[trows]), torch.log1p(tgt), msk)
            (loss / micro_per_step).backward()
            last_loss = float(loss.detach().cpu())
            if (b + 1) % micro_per_step == 0 or b == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, args.grad_clip)
                opt.step()
                sched.step()
                opt.zero_grad()
                steps += 1
                if time.time() > deadline:
                    stopped = True
                    break
        print(f"[arc-lora] epoch {ep + 1}/{args.lora_epochs} steps={steps}/{total} "
              f"last_loss={last_loss:.4f} elapsed={time.time() - ep_t0:.1f}s stopped={stopped}", flush=True)
        if stopped:
            break
    opt.zero_grad()
    encoder.eval()
    headset.cpu().eval()
    return {"optimizer_steps": steps, "planned_steps": total, "early_stopped_on_runtime": stopped,
            "last_loss": last_loss, "lr_lora": args.lr_lora, "lr_head": args.lr_head,
            "batch_size": args.lora_batch_size, "grad_accum": args.grad_accum, "grad_clip": args.grad_clip}


# ----------------------------------------------------------------------------- comparison / export
def deltas(arm, base):
    out = {}
    for key, value in arm.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            out[key] = deltas(value, base[key])
        elif isinstance(value, (int, float)) and isinstance(base.get(key), (int, float)):
            out[key] = value - base[key]
    return out


def head_to_head(result):
    base = MOBIUS_V6_1_BASELINE
    abst = result["ure1_abstention"]
    return {
        "baseline": base["receipt"],
        "val_calibrated_macro_delta": deltas(result["val_calibrated"]["macro"], base["val_calibrated_macro"]),
        "val_raw_macro_delta": deltas(result["val_raw"]["macro"], base["val_raw_macro"]),
        "val_calibrated_per_head_delta": {
            h: deltas({k: v for k, v in m.items() if k != "count"}, base["val_calibrated_per_head"].get(h, {}))
            for h, m in result["val_calibrated"]["per_head"].items()},
        "hardneg_calibrated_macro_delta": deltas(result["hardneg_calibrated"]["macro"], base["hardneg_calibrated_macro"]),
        "hardneg_flip_rate_delta": result["hardneg_calibrated"]["paired_directional_flip_rate"]
        - base["hardneg_calibrated_flip_rate"],
        "hardneg_unsafe_acceptances_delta": result["hardneg_unsafe_acceptances"] - base["hardneg_unsafe_acceptances"],
        "unsafe_acceptances_val_delta": {h: result["unsafe_acceptances_val"][h] - base["unsafe_acceptances_val"][h]
                                         for h in base["unsafe_acceptances_val"]},
        "ure1_abstention_calibrated_delta": deltas(abst["calibrated"], base["abstention_calibrated"]),
        "abstention_threshold_accuracy_delta": abst["threshold"]["accuracy"] - base["abstention_max_p_threshold_accuracy"],
        "token_usage": "no MOBIUS baseline exists for token usage regression",
    }


def recommend_arm(results):
    eligible = {}
    for arm, res in results.items():
        if res["hardneg_unsafe_acceptances"] != 0:
            continue
        if arm == "arc_lora_r16" and res.get("max_abs_encoder_diff") != 0.0:
            continue
        nll_value = res["val_calibrated"]["macro"]["nll"]
        if nll_value is not None:
            eligible[arm] = nll_value
    return min(eligible, key=eligible.get) if eligible else "none"


def export_bundle(out_dir, out_tar, tensors, model_dir, calibration, receipt):
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, state in tensors.items():
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in state.items()}, str(out_dir / filename))
    write_json(out_dir / "validation_calibration.json", calibration)
    write_json(out_dir / "eval_receipt.json", receipt)
    for notice in ("LICENSE", "NOTICE"):
        if model_dir and (Path(model_dir) / notice).is_file():
            shutil.copyfile(Path(model_dir) / notice, out_dir / notice)
    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out_dir / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files), encoding="utf-8")
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz", compresslevel=3) as bundle:
        for path in sorted(out_dir.iterdir()):
            if path.is_file() and path.resolve() != out_tar.resolve():
                bundle.add(path, arcname=path.name)


# ----------------------------------------------------------------------------- model loading
def load_encoder(model_dir, device):
    import torch
    import transformers
    from safetensors import safe_open

    model_dir = Path(model_dir)
    for filename, digest in EXPECTED_SHA256.items():
        if sha256_file(model_dir / filename) != digest:
            raise ValueError(f"SHA256 mismatch for {filename}")
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    encoder = transformers.Qwen3_5TextModel(transformers.Qwen3_5TextConfig(**cfg["text_config"]))
    encoder.config.use_cache = False
    prefix = "model.language_model."
    state = {}
    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as handle:
        for key in handle.keys():  # noqa: SIM118
            if key.startswith(prefix):
                state[key[len(prefix):]] = handle.get_tensor(key)
    if len(state) != 161:
        raise ValueError(f"expected 161 language-model tensors, found {len(state)}")
    encoder.load_state_dict(state, strict=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    encoder = encoder.to(device=device, dtype=dtype).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    if len(encoder.layers) != 12 or encoder.config.hidden_size != 1024:
        raise ValueError("unexpected ARC encoder layout")
    return encoder


# ----------------------------------------------------------------------------- pipeline
def run(args):
    import numpy as np
    import torch

    t_start = time.time()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dry = args.dry_run
    device = torch.device("cpu" if dry or not torch.cuda.is_available() else "cuda")
    model_dir, heads_path = None, None
    if dry:
        encoder, tokenizer = DummyEncoder(), DummyTokenizer()
        splits = make_dry_splits()
        verify_no_leakage(splits)
        specs = synthetic_abstention_specs(ABSTENTION_SEED, 20, 10)
    else:
        install_dependencies()
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        model_dir = Path(args.model_dir) if args.model_dir else Path(snapshot_download(
            MODEL_ID,
            allow_patterns=[
                "config.json", "model.safetensors", "tokenizer*", "vocab.json", "merges.txt",
                "chat_template.jinja", "runtime/heads.safetensors", "LICENSE", "NOTICE",
            ],
        ))
        encoder = load_encoder(model_dir, device)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        heads_path = model_dir / "runtime" / "heads.safetensors"
        splits = verify_datasets(args.data_dir)
        specs = synthetic_abstention_specs(ABSTENTION_SEED, 240, 60)
    verify_synthetic_disjoint(specs, splits)
    readout, readout_info = pick_readout(encoder, tokenizer, heads_path, device, dry)
    items = build_items(splits, specs, lambda t: tokenizer.encode(t, add_special_tokens=False), args.max_seq_len)
    emb = {s: extract_embeddings(encoder, [i["ids"] for i in its], readout, device, args.batch_size)
           for s, its in items.items()}
    dim = emb["train"].shape[1]
    probes = items["val"][:8]
    probe_ids = [i["ids"] for i in probes]
    probe_before = extract_embeddings(encoder, probe_ids, readout, device, len(probe_ids))
    results = {}

    def one_row(headset):
        def run_one(it):
            with torch.no_grad():
                raw = encode_batch(encoder, [it["ids"]], readout, device).cpu()
                for head in it["heads"]:
                    headset(head, raw)
        return run_one

    def peak():
        return float(torch.cuda.max_memory_allocated() / 2 ** 30) if device.type == "cuda" else None

    # Arm A: frozen embeddings + decoupled MLP heads
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    head_a = train_frozen(make_headset(dim, args.seed), items, emb, args.frozen_epochs, args.seed)
    res_a = evaluate_arm(head_a, items, emb)
    res_a["latency_batch1"] = measure_latency(one_row(head_a), items["val"], device)
    res_a["peak_vram_gib"] = peak()
    res_a["encoder_mutation_max_abs"] = 0.0
    results["arc_frozen_mlp"] = res_a

    # Arm B: LoRA r16 jointly with warm-started heads
    n_lora = inject_lora(encoder, args.lora_rank, args.lora_alpha, args.lora_dropout)
    head_b = copy.deepcopy(head_a)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_lora = time.time()
    report = train_lora_joint(encoder, head_b, items, args, readout, device)
    report.update(lora_modules_injected=n_lora, seconds=time.time() - t_lora, epochs=args.lora_epochs)
    set_lora_scale(encoder, 0.0)
    probe_off = extract_embeddings(encoder, probe_ids, readout, device, len(probe_ids))
    max_diff = float((probe_off - probe_before).abs().max())
    set_lora_scale(encoder, 1.0)
    emb_b = {s: extract_embeddings(encoder, [i["ids"] for i in items[s]], readout, device, args.batch_size)
             for s in ("val", "hardneg_val", "abst_val")}
    res_b = evaluate_arm(head_b, items, emb_b)
    res_b["latency_batch1"] = measure_latency(one_row(head_b), items["val"], device)
    res_b["peak_vram_gib"] = peak()
    res_b["max_abs_encoder_diff"] = max_diff
    res_b["adapter_off_probe_rows"] = len(probe_ids)
    res_b["training"] = report
    results["arc_lora_r16"] = res_b

    recommended = recommend_arm(results)
    comparison = {arm: head_to_head(res) for arm, res in results.items()}
    receipt = {
        "receipt": RECEIPT, "dry_run": dry, "attribution": ATTRIBUTION, "model_id": MODEL_ID,
        "expected_sha256": EXPECTED_SHA256, "readout_alignment": readout_info, "readout": readout,
        "seed": args.seed, "max_seq_len": args.max_seq_len,
        "datasets": {s: len(r) for s, r in splits.items()},
        "synthetic_abstention": {"seed": ABSTENTION_SEED, **{k: len(v) for k, v in specs.items()}},
        "train_eval_identifier_overlap": 0, "device": str(device),
        "torch": torch.__version__, "runtime_seconds": time.time() - t_start,
        "mobius_v6_1_baseline": MOBIUS_V6_1_BASELINE,
        "arms": results, "head_to_head_vs_mobius_v6_1": comparison, "recommended_arm": recommended,
    }
    calibration = {a: r["calibration"] | {"ure1_abstention": r["ure1_abstention"]["abstention_max_p_threshold"]}
                   for a, r in results.items()}
    receipt, calibration = clean(receipt), clean(calibration)
    export_bundle(
        args.out_dir, args.out_tar,
        {"heads_epyc_frozen.safetensors": head_a.state_dict(), "heads_epyc_lora.safetensors": head_b.state_dict(),
         "lora_adapter.safetensors": lora_state(encoder)},
        model_dir, calibration, receipt)
    summary = {
        "receipt": RECEIPT, "dry_run": dry, "recommended_arm": recommended, "out_tar": str(args.out_tar),
        "arms": {a: {"val_cal_nll": r["val_calibrated"]["macro"]["nll"], "val_cal_acc": r["val_calibrated"]["macro"]["accuracy"],
                     "hardneg_flip": r["hardneg_calibrated"]["paired_directional_flip_rate"],
                     "hardneg_unsafe": r["hardneg_unsafe_acceptances"],
                     "abst_acc": r["ure1_abstention"]["calibrated"]["accuracy"],
                     "p50_ms": r["latency_batch1"]["p50_ms"], "vram_gib": r["peak_vram_gib"]}
                 for a, r in results.items()},
        "adapter_off_max_abs_diff": max_diff,
    }
    print("[summary] " + json.dumps(clean(summary), sort_keys=True, separators=(",", ":")))
    return receipt


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="/content/dm_lora_v6_train")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--out-dir", default="/content/arc_local_multihead_v1_out")
    p.add_argument("--out-tar", default="/content/arc_local_multihead_v1_out.tar.gz")
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--frozen-epochs", type=int, default=40)
    p.add_argument("--lora-epochs", type=int, default=3)
    p.add_argument("--max-runtime-sec", type=float, default=1200.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lora-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lr-lora", type=float, default=1.5e-4)
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    return p


def main(argv=None):
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
