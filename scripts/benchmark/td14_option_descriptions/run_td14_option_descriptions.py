#!/usr/bin/env python3
"""Compare inline and per-candidate conditions on the frozen TD-16 fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, product
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve()
CHECKOUT = Path("/mnt/raid0/llm/epyc-orchestrator")
ROOT = next(
    root for root in (*HERE.parents, CHECKOUT)
    if (root / "src/typed_decisions/types.py").is_file()
)
sys.path.insert(0, str(ROOT))

from src.typed_decisions.types import Question, QuestionKind

FIXTURE_SHA256 = "937c4ff28332e7541c92aa62d5ab7b7100c4b4c322cb2524141e807889e0f315"
FIXTURE_REL = Path("research/fixtures/td16-hunch-20261102/td16-lookalikes.jsonl")
FIXTURE_ROOTS = (ROOT, ROOT.parent / "epyc-root", CHECKOUT.parent / "epyc-root")
DEFAULT_FIXTURE = next((p / FIXTURE_REL for p in FIXTURE_ROOTS if (p / FIXTURE_REL).is_file()),
                       FIXTURE_ROOTS[-1] / FIXTURE_REL)
STATE = "Judge each item independently, using only the item's own text."
MODES = ("native", "json")
VARIANTS = ("undescribed", "described")
ORDERS = ("AB", "BA")
CELLS = tuple(product(MODES, VARIANTS, ORDERS))
ROLE = "worker_general"
PII = re.compile(r"(?<!\d)\d{12,19}(?!\d)")


def load_items(path=DEFAULT_FIXTURE):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError("fixture does not match the frozen TD-16 SHA-256")
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(items) != 240 or sum(item["label"] for item in items) != 80:
        raise ValueError("expected 240 items with 80 positive labels")
    return items


def make_question(item, variant, order):
    check = item["check"]
    context = "\n".join(f"{key}: {value}" for key, value in sorted(item["context"].items()))
    text = f"{check['question']}\n{context}"
    conditions = {"A": check["yes_if"], "B": check["no_if"]}
    descriptions = tuple(conditions[key] for key in order)
    if variant == "undescribed":
        text += "\n" + "\n".join(f"{key}: {desc}" for key, desc in zip("AB", descriptions))
        descriptions = ()
    return Question(id=item["id"], kind=QuestionKind.CHOICE, text=text,
                    options=("A", "B"), option_descriptions=descriptions)


def live_client(url):
    from src.llm_primitives import LLMPrimitives

    return LLMPrimitives(mock_mode=False, server_urls={ROLE: url}, server_urls_source="override")


def collect(items, urls, max_workers, run_fn=None, client_factory=live_client):
    if run_fn is None:
        from src.typed_decisions.runner import run_typed_decisions as run_fn

    clients = [client_factory(url) for url in urls]
    ordered = sorted(items, key=lambda item: item["id"])
    random.Random(16).shuffle(ordered)  # Match TD-16's catalogue composition.
    batches = [ordered[i:i + 8] for i in range(0, len(ordered), 8)]
    scores = {cell: {} for cell in CELLS}

    def run_batch(job):
        index, batch = job
        client = clients[index % len(clients)]
        rows = {}
        # Rotate request order across batches to reduce systematic warm-up effects.
        offset = index % len(CELLS)
        for mode, variant, order in CELLS[offset:] + CELLS[:offset]:
            questions = [make_question(item, variant, order) for item in batch]
            result = run_fn(client, state=STATE, questions=questions, role=ROLE, mode=mode)
            yes_key = order[0]  # AB maps yes to A, BA maps yes to B.
            readouts = {}
            for decision in result.decisions:
                score = decision.probabilities.get(yes_key)
                if score is not None and 0 <= score <= 1:
                    readouts[decision.question_id] = float(score)
            rows[mode, variant, order] = readouts
        return rows

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for rows in pool.map(run_batch, enumerate(batches)):
            for cell, readouts in rows.items():
                scores[cell].update(readouts)
    return scores


def auroc(scores, labels):
    """Count positive/negative wins by score group, crediting ties by half."""
    negatives = sum(label == 0 for label in labels)
    positives = len(labels) - negatives
    if not positives or not negatives:
        return None
    wins = seen_negatives = 0
    for _, group in groupby(sorted(zip(scores, labels)), key=lambda row: row[0]):
        group_labels = [label for _, label in group]
        pos = sum(group_labels)
        neg = len(group_labels) - pos
        wins += pos * (seen_negatives + neg / 2)
        seen_negatives += neg
    return wins / (positives * negatives)


def accuracy(scores, labels):
    return sum((s >= 0.5) == y for s, y in zip(scores, labels)) / len(labels) if labels else None


def brier(scores, labels):
    return sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(labels) if labels else None


def ece(scores, labels):
    residuals = [0.0] * 10
    for score, label in zip(scores, labels):
        residuals[min(int(score * 10), 9)] += score - label
    return sum(map(abs, residuals)) / len(labels) if labels else None


def mcnemar(b, c):
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n))
    return {"b_undescribed_only": b, "c_described_only": c, "p_two_sided": p}


def percentile(sorted_values, quantile):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * quantile
    lo, hi = math.floor(position), math.ceil(position)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (position - lo)


def paired_bootstrap(undescribed, described, labels, n_boot, seed):
    metrics = {"delta_acc": accuracy, "delta_auroc": auroc, "delta_brier": brier}
    samples = {key: [] for key in metrics}

    def differences(indices):
        u = [undescribed[i] for i in indices]
        d = [described[i] for i in indices]
        y = [labels[i] for i in indices]
        for key, metric in metrics.items():
            before, after = metric(u, y), metric(d, y)
            yield key, after - before if before is not None and after is not None else None

    point = dict(differences(range(len(labels))))
    rng = random.Random(seed)
    if labels:
        for _ in range(n_boot):
            indices = [rng.randrange(len(labels)) for _ in labels]
            for key, delta in differences(indices):
                if delta is not None:
                    samples[key].append(delta)
    report = {}
    for key, values in samples.items():
        values.sort()
        report[key] = {"point": point[key], "lo": percentile(values, 0.025),
                       "hi": percentile(values, 0.975), "reps": len(values)}
    return report


def summarize(items, scores, disagreement):
    answered = [item for item in items if item["id"] in scores]
    values = [scores[item["id"]] for item in answered]
    labels = [item["label"] for item in answered]
    per_kind = {}
    for kind in sorted({item["kind"] for item in items}):
        group = [item for item in items if item["kind"] == kind]
        rows = [item for item in group if item["id"] in scores]
        per_kind[kind] = {
            "n_items": len(group), "answered": len(rows),
            "accuracy": accuracy([scores[item["id"]] for item in rows], [item["label"] for item in rows]),
        }
    return {
        "n_items": len(items), "answered": len(answered), "accuracy": accuracy(values, labels),
        "auroc": auroc(values, labels), "brier": brier(values, labels), "ece": ece(values, labels),
        "order_disagree": disagreement, "per_kind": per_kind,
    }


def compare(items, before, after, n_boot, seed):
    paired = [item for item in items if item["id"] in before and item["id"] in after]
    u = [before[item["id"]] for item in paired]
    d = [after[item["id"]] for item in paired]
    y = [item["label"] for item in paired]
    correct_u = [(score >= 0.5) == label for score, label in zip(u, y)]
    correct_d = [(score >= 0.5) == label for score, label in zip(d, y)]
    b = sum(left and not right for left, right in zip(correct_u, correct_d))
    c = sum(right and not left for left, right in zip(correct_u, correct_d))
    ci = paired_bootstrap(u, d, y, n_boot, seed)
    bounds = (ci["delta_acc"]["lo"], ci["delta_auroc"]["lo"], ci["delta_brier"]["hi"])
    passed = (
        bool(items) and len(paired) * 5 >= len(items) * 4
        and all(bound is not None for bound in bounds)
        and bounds[0] >= 0 and bounds[1] >= 0 and bounds[2] <= 0
    )
    return {"paired_answered": len(paired), "mcnemar": mcnemar(b, c),
            "bootstrap_ci95": ci, "no_harm_pass": passed}


def analyze(items, scores, n_boot, seed):
    arms = {}
    for mode in MODES:
        views = {}
        arm = {}
        for variant in VARIANTS:
            ab, ba = (scores[mode, variant, order] for order in ORDERS)
            both = ab.keys() & ba.keys()
            n_disagree = sum((ab[key] >= 0.5) != (ba[key] >= 0.5) for key in both)
            disagreement = {"n": len(both), "disagree": n_disagree,
                            "rate": n_disagree / len(both) if both else None}
            views[variant] = {"AB": ab, "BA": ba,
                              "averaged": {key: (ab[key] + ba[key]) / 2 for key in both}}
            arm[variant] = {view: summarize(items, values, disagreement)
                            for view, values in views[variant].items()}
        arm["paired"] = {view: compare(items, views["undescribed"][view], views["described"][view],
                                       n_boot, seed) for view in views["undescribed"]}
        arm["no_harm_pass"] = arm["paired"]["averaged"]["no_harm_pass"]
        arms[mode] = arm
    return arms


def round_floats(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item) for item in value]
    return value


def write_report(path, report):
    payload = json.dumps(round_floats(report), indent=2, allow_nan=False) + "\n"
    if PII.search(payload):
        raise ValueError("output failed the bare-digit PII check")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(payload, encoding="utf-8")


def local_urls(spec):
    urls = []
    for entry in spec.split(","):
        url = urlsplit(entry.strip())
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
                or url.username is not None or not url.port or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ValueError("expected comma-separated local HTTP sidecar URLs with explicit ports")
        urls.append(f"http://{url.netloc}")
    return list(dict.fromkeys(urls))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.n_boot < 1 or args.max_workers < 1:
        parser.error("--n-boot and --max-workers must be positive")
    if not args.dry_run and (not args.server_url or args.out is None):
        parser.error("live runs require --server-url and --out")
    try:
        urls = local_urls(args.server_url) if args.server_url else []
    except ValueError as exc:
        parser.error(str(exc))

    items = load_items()
    report = {"fixture_sha256": FIXTURE_SHA256, "n_items": len(items), "dry_run": args.dry_run,
              "n_boot": args.n_boot, "seed": args.seed}
    if args.dry_run:
        from src.typed_decisions.native import build_native_prompt
        from src.typed_decisions.runner import _build_catalog

        for variant, order in product(VARIANTS, ORDERS):
            questions = [make_question(item, variant, order) for item in items]
            for prompt in (build_native_prompt(STATE, questions), _build_catalog(questions)):
                for question in questions:
                    for key, desc in zip(question.options, question.option_descriptions):
                        if f"candidate description [{key}]: {desc}" not in prompt:
                            raise ValueError("description missing from rendered prompt")
        print(f"Dry run validated {len(items)} items across {len(CELLS)} cells.")
    else:
        arms = analyze(items, collect(items, urls, args.max_workers), args.n_boot, args.seed)
        report.update(
            arms=arms, server_urls=urls, max_workers=args.max_workers,
            no_harm_pass=all(arm["no_harm_pass"] for arm in arms.values()),
            no_harm_rule="At least 80% paired coverage and zero-margin 95% CI bounds "
                         "(accuracy and AUROC lower bounds >= 0, Brier upper bound <= 0). "
                         "Arm and overall flags use order-averaged scores.",
            scoring="Both modes use reported P(yes), with yes predicted at P(yes) >= 0.5. "
                    "Averaged scores and disagreement require both orders.",
        )
    if args.out is not None:
        write_report(args.out, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
