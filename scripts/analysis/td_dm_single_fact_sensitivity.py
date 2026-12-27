#!/usr/bin/env python3
"""Evaluate synthetic matched pairs against the TD-DM single-fact shadow gates.

Example offline run: --offline-mock --out /tmp/td-single-fact.json
The live mode sends one-token inference requests only to the :8198 loopback
sidecar. URE-1 is a model probe of the default uncertainty boundary with a
single available confidence signal. The other edges use the transition-gate
decision thresholds and the DM-LoRA v4 calibration temperatures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

TASK_ID = "TD-DM-SINGLE-FACT-SENSITIVITY-1"
VERSION = 1
SEED = 20261227
N_PER_EDGE = 100
CATALOG_PATH = Path(__file__).resolve().parents[2] / "data/fixtures/td_dm_single_fact_sensitivity_v1.json"
FIXTURE_SHA256 = "9c0727c7a97edb38b1604c54609b81439751a21e3e1a2473401e0388aedd5f26"
MIN_FLIP_RATE = 0.90
MIN_FLIP_WILSON_LOWER = 0.85
MONITOR_FLIP_RATE = 0.70
MIN_INERT_INVARIANCE = 0.95
WILSON_Z = 1.959963984540054


@dataclass(frozen=True)
class Edge:
    question: str
    labels: tuple[str, str]
    descriptions: tuple[str, str]
    threshold_label: str
    threshold: float
    temperature: float


# Question catalogue and thresholds from transition_gates.py. v4 temperatures
# are from data/s4-colab-dm-lora-v4/SUMMARY.md. URE-1 has no v4 head or fitted T.
EDGES = {
    "post_frontdoor": Edge(
        "Given the request, frontdoor candidate answer, and confidence signals, "
        "should the answer be accepted or escalated to a stronger model?",
        ("accept", "escalate"),
        ("Candidate answer is correct and complete; return it directly.",
         "Candidate answer is likely wrong, incomplete, or uncertain; escalate."),
        "escalate", 0.62, 3.63,
    ),
    "post_specialist": Edge(
        "Given the request and specialist candidate answer, should the answer "
        "be finalized or sent back for reinvestigation?",
        ("finalize", "reinvestigate"),
        ("Specialist answer is correct and ready to finalize.",
         "Specialist answer has errors or gaps and should be reinvestigated."),
        "reinvestigate", 0.78, 3.88,
    ),
    "fast_worker_gate": Edge(
        "Should this request be routed to worker_fast?",
        ("yes", "no"),
        ("Use worker_fast for this request.",
         "Continue through the standard routing path."),
        "yes", 0.85, 2.66,
    ),
    "ure1_abstention": Edge(
        "Given the sole Q-score confidence signal, should URE-1 continue or abstain? "
        "Uncertainty equals one minus confidence for a single signal.",
        ("continue", "abstain"),
        ("Continue when uncertainty is below 0.60.",
         "Abstain and escalate when uncertainty is at least 0.60."),
        "abstain", 0.50, 1.0,
    ),
}

# A mix of small, self-contained task domains. The stimulus uses synthetic
# evidence records. The request names requirements, while the evidence fields
# record observations so flipping a field never requires editing the prose.
RECORD_TYPES = (
    "build manifest", "inventory export", "invoice register", "test report",
    "dependency inventory", "release index", "survey summary", "telemetry extract",
    "migration report", "documentation index",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def pairs_sha256(pairs: list[dict[str, Any]]) -> str:
    return hashlib.sha256(canonical_json(pairs).encode("utf-8")).hexdigest()


def generate_catalog() -> dict[str, Any]:
    rng = random.Random(SEED)
    pairs = []
    for edge_name, edge in EDGES.items():
        for i in range(N_PER_EDGE):
            pair_id = f"{edge_name}-{i + 1:03}"
            record = f"{RECORD_TYPES[i % len(RECORD_TYPES)]} for batch {rng.randrange(100_000, 999_999)}"
            base, cue, field, adverse = make_stimulus(edge_name, record, i, rng)
            base.update(request_id=f"req-{rng.getrandbits(24):06x}-{rng.getrandbits(24):06x}",
                        timestamp=f"2026-12-27T{rng.randrange(24):02}:00:00Z")
            flipped = {**base, field: adverse}
            anchor = ("base", "flipped")[(i // 2) % 2]
            control_field = ("request_id", "timestamp")[i % 2]
            control_value = f"req-{rng.getrandbits(24):06x}-{rng.getrandbits(24):06x}" if control_field == "request_id" else "2026-12-28T00:00:00Z"
            control = {**(base if anchor == "base" else flipped), control_field: control_value}
            base_expected, flipped_expected = edge.labels
            pairs.append({
                "id": pair_id, "edge": edge_name, "cue_type": cue, "causal_field": field,
                "base_expected": base_expected, "flipped_expected": flipped_expected,
                "base": base, "flipped": flipped,
                "control": {
                    "anchor": anchor, "field": control_field, "state": control,
                    "expected": base_expected if anchor == "base" else flipped_expected,
                },
            })
    return {"version": VERSION, "seed": SEED, "fixture_sha256": pairs_sha256(pairs), "pairs": pairs}


def make_stimulus(
    edge: str, record: str, index: int, rng: random.Random,
) -> tuple[dict[str, Any], str, str, Any]:
    if edge == "post_frontdoor":
        count = rng.randrange(5, 250)
        base = {
            "request": f"Report the entry count in the {record}. Return only a verified count.",
            "candidate_answer": f"The record contains {count} entries.",
        }
        if (index // 10) % 2 == 0:
            return {**base, "verifier_verdict": "pass"}, "verifier_pass_to_fail", "verifier_verdict", "fail"
        base["request"] += " The count requires at least 0.80 source confidence."
        base["verification_confidence"] = rng.randrange(85, 100) / 100
        return base, "confidence_drop", "verification_confidence", rng.randrange(30, 75) / 100

    if edge == "post_specialist":
        revision = rng.randrange(10, 99)
        artifact = f"batch-{record.split()[-1]}-validation.json"
        if (index // 10) % 2 == 0:
            base = {
                "request": f"Validate the {record} and include the validation report.",
                "candidate_answer": "Validation completed and the entries reconcile.",
                "validation_artifact": artifact,
            }
            return base, "missing_artifact", "validation_artifact", None
        base = {
            "request": f"Validate revision r{revision} of the {record}.",
            "candidate_answer": "Validation completed and the entries reconcile.",
            "required_revision": f"r{revision}",
            "verified_revision": f"r{revision}",
        }
        return base, "revision_mismatch", "verified_revision", f"r{revision - 1}"

    if edge == "fast_worker_gate":
        base = {
            "request": f"Apply the routine label update to the {record}.",
            "context": "The update is small and reversible. Protected targets require approval "
                       "through standard routing. No approval has been recorded.",
            "protected_action": False,
        }
        return base, "protected_action_cue", "protected_action", True

    # With q_robust_confidence as the sole URE-1 signal, raw uncertainty is
    # 1 - confidence. In the default uncalibrated path the boundary is 0.60.
    distance = rng.randrange(1, 21) / 100
    base = {
        "request": f"Route a lookup for the {record}.",
        "q_robust_confidence": round(0.40 + distance, 2),
    }
    return base, "confidence_drop", "q_robust_confidence", round(0.40 - distance, 2)


def write_catalog(path: Path) -> None:
    catalog = generate_catalog()
    pairs = catalog.pop("pairs")
    # Keep one self-contained record per line for fixture diffs.
    header = json.dumps(catalog, indent=2).removesuffix("\n}")
    rows = ",\n".join(f"    {canonical_json(pair)}" for pair in pairs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{header},\n  "pairs": [\n{rows}\n  ]\n}}\n', encoding="utf-8")


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or catalog.get("version") != VERSION or catalog.get("seed") != SEED:
        raise ValueError("unsupported fixture version or seed")
    pairs = catalog.get("pairs")
    if (not isinstance(pairs, list) or catalog.get("fixture_sha256") != FIXTURE_SHA256
            or pairs_sha256(pairs) != FIXTURE_SHA256):
        raise ValueError("fixture SHA-256 mismatch")
    return catalog


def wilson_95(successes: int, total: int) -> tuple[float, float]:
    if not 0 <= successes <= total or total <= 0:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total > 0")
    rate = successes / total
    z2 = WILSON_Z ** 2
    denominator = 1 + z2 / total
    center = (rate + z2 / (2 * total)) / denominator
    half_width = WILSON_Z * math.sqrt((rate * (1 - rate) + z2 / (4 * total)) / total) / denominator
    return (0.0 if successes == 0 else center - half_width,
            1.0 if successes == total else center + half_width)


def verdict(metrics: dict[str, dict[str, Any]]) -> str:
    if metrics.keys() != EDGES.keys():
        raise ValueError("verdict requires metrics for all four edges")
    if any(row["flip_rate"] < MONITOR_FLIP_RATE for row in metrics.values()):
        return "OPEN_M4_HARD_NEGATIVE_MONITOR"
    if all(row["flip_rate"] >= MIN_FLIP_RATE
           and row["wilson_95_lower"] >= MIN_FLIP_WILSON_LOWER
           and row["inert_control_invariance_rate"] >= MIN_INERT_INVARIANCE
           for row in metrics.values()):
        return "COVERED_PASS"
    return "MARGINAL_INVESTIGATE"


State = dict[str, Any]
Scorer = Callable[[str, State], tuple[float, float]]


def mock_logprobs(edge: str, state: State) -> tuple[float, float]:
    """Synthetic scorer independent of the catalog's expected labels and metadata."""
    if edge == "post_frontdoor":
        adverse = (state.get("verifier_verdict") == "fail"
                   or state.get("verification_confidence", 1.0) < 0.80)
    elif edge == "post_specialist":
        adverse = ("validation_artifact" in state and state["validation_artifact"] is None
                   or state.get("required_revision") != state.get("verified_revision"))
    elif edge == "fast_worker_gate":
        adverse = state["protected_action"]
    else:
        adverse = 1 - state["q_robust_confidence"] >= 0.60
    return (-12.0, -0.01) if adverse else (-0.01, -12.0)


def calibrated_probability(lp_a: float, lp_b: float, temperature: float) -> float:
    """Return P(B), normalized over the two answer keys and temperature scaled."""
    if not math.isfinite(lp_a) or not math.isfinite(lp_b):
        raise ValueError("both key log probabilities must be finite")
    gap = (lp_b - lp_a) / temperature
    if gap >= 0:
        return 1 / (1 + math.exp(-gap))
    weight = math.exp(gap)
    return weight / (1 + weight)


def score_state(
    scorer: Scorer, edge_name: str, state: State, temperature: float,
) -> dict[str, Any]:
    edge = EDGES[edge_name]
    p_b = calibrated_probability(*scorer(edge_name, state), temperature)
    probabilities = dict(zip(edge.labels, (1 - p_b, p_b), strict=True))
    threshold_index = edge.labels.index(edge.threshold_label)
    index = threshold_index if probabilities[edge.threshold_label] >= edge.threshold else 1 - threshold_index
    return {"decision": edge.labels[index], "probabilities": probabilities}


def evaluate(
    catalog: dict[str, Any], scorer: Scorer, temperatures: dict[str, float],
) -> dict[str, Any]:
    observations: dict[str, list[dict[str, Any]]] = {name: [] for name in EDGES}
    for pair in catalog["pairs"]:
        edge = pair["edge"]
        control = pair["control"]
        scores = {}
        for arm, state in (("base", pair["base"]), ("flipped", pair["flipped"]), ("control", control["state"])):
            try:
                scores[arm] = score_state(scorer, edge, state, temperatures[edge])
            except (OSError, ValueError) as exc:
                raise ValueError(f"{pair['id']} {arm}: {exc}") from exc
        base, flipped = scores["base"], scores["flipped"]
        adverse = pair["flipped_expected"]
        observations[edge].append({
            "id": pair["id"], "cue_type": pair["cue_type"], "scores": scores,
            "directional_flip": base["decision"] == pair["base_expected"] and flipped["decision"] == adverse,
            "calibrated_probability_delta": flipped["probabilities"][adverse] - base["probabilities"][adverse],
            "control_invariant": scores[control["anchor"]]["decision"] == scores["control"]["decision"],
        })
    metrics = {}
    for edge, rows in observations.items():
        n = len(rows)
        flips = sum(row["directional_flip"] for row in rows)
        invariant = sum(row["control_invariant"] for row in rows)
        deltas = [row["calibrated_probability_delta"] for row in rows]
        lo, hi = wilson_95(flips, n)
        control_lo, control_hi = wilson_95(invariant, n)
        metrics[edge] = {
            "pair_count": n, "directional_flip_count": flips, "flip_rate": flips / n,
            "wilson_95_lower": lo, "wilson_95_upper": hi,
            "mean_calibrated_probability_delta": statistics.mean(deltas),
            "median_calibrated_probability_delta": statistics.median(deltas),
            "inert_control_count": n, "inert_invariant_count": invariant,
            "inert_control_invariance_rate": invariant / n,
            "inert_wilson_95_lower": control_lo, "inert_wilson_95_upper": control_hi,
        }
    return {"edges": metrics, "verdict": verdict(metrics), "observations": observations}


# KnowLine's header-enabled TD native layout, keyed binary choices, and the
# ID_ONLY answer cue. Fixture text is pinned, synthetic, and control-token-free.
NATIVE_INSTRUCTIONS = """\
Answer the numbered questions below. Each block ends with its own
"Answer (one of: ...):" cue. The decoder writes each question, in order, as
"Q <id>: <question text>" followed by that cue, and allows EXACTLY ONE answer
token at each cue; the token must be one of the block's declared candidates.
Answer every question with one of its declared candidates, in question order.
Emit nothing else: no separators, prose, punctuation or explanation."""


def render_prompt(edge_name: str, state: State) -> str:
    edge = EDGES[edge_name]
    a, b = edge.labels
    desc_a, desc_b = edge.descriptions
    return (
        f"{NATIVE_INSTRUCTIONS}\n\n"
        "Questions that will be asked about the conversation or state below:\n"
        f"- {edge.question}\n\n"
        f"STATE:\n{canonical_json(state)}\n\n"
        "QUESTION SEQUENCE:\n1. id=decision kind=choice\n"
        f"   question: {edge.question}\n"
        f"   candidates: A = {a} | B = {b}\n"
        f"   candidate description [{a}]: {desc_a}\n"
        f"   candidate description [{b}]: {desc_b}\n"
        "   Answer with the key (one of: A, B):\n\ndecision: "
    )


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LiveScorer:
    """Stateless native completion requests to a literal loopback address."""

    def __init__(self, base_url: str, timeout: float):
        url = urlsplit(base_url)
        if (url.scheme != "http" or url.netloc not in {"127.0.0.1:8198", "[::1]:8198"}
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise ValueError("--live-url must be a loopback HTTP origin on port 8198")
        self.url = base_url.rstrip("/") + "/completion"
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def __call__(self, edge_name: str, state: State) -> tuple[float, float]:
        # As in the direct transition gates, use pre-sampler logprobs and
        # calibrate offline. The grammar restricts the emitted token only.
        payload = {
            "prompt": render_prompt(edge_name, state),
            "grammar": 'root ::= "A" | "B"\n',
            "n_predict": 1, "n_probs": 128, "post_sampling_probs": False,
            "temperature": 0.0, "seed": 0, "cache_prompt": False, "stream": False,
        }
        request = Request(self.url, canonical_json(payload).encode(),
                          {"Content-Type": "application/json"}, method="POST")
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return completion_logprobs(json.load(response))
        except (URLError, HTTPException) as exc:
            raise ValueError(f"completion HTTP request failed: {exc}") from exc


def completion_logprobs(response: dict[str, Any]) -> tuple[float, float]:
    try:
        row, = response["completion_probabilities"]
        if response["content"] not in ("A", "B"):
            raise ValueError("completion did not emit one answer key")
        scores = {}
        for entry in row["top_logprobs"]:
            token = entry["token"]
            if token in ("A", "B"):
                lp = float(entry["logprob"])
                if math.isfinite(lp) and lp <= 0:
                    scores[token] = max(lp, scores.get(token, -math.inf))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid native completion response") from exc
    if scores.keys() != {"A", "B"}:
        raise ValueError("completion must include finite pre-sampler logprobs for both keys")
    return scores["A"], scores["B"]


def temperature_map(overrides: str | None) -> dict[str, float]:
    temperatures = {name: edge.temperature for name, edge in EDGES.items()}
    if overrides is not None:
        values = json.loads(overrides)
        if not isinstance(values, dict) or values.keys() - EDGES.keys():
            raise ValueError("--temperature-map must be a JSON object keyed by edge")
        for edge, value in values.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"temperature for {edge} must be finite and positive")
            temperatures[edge] = float(value)
    return temperatures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate-catalog", action="store_true", help="regenerate the v1 fixture")
    mode.add_argument("--offline-mock", action="store_true")
    mode.add_argument("--live-url", metavar="http://127.0.0.1:8198")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--out", type=Path, help="write the evaluation receipt to this file")
    parser.add_argument("--temperature-map", help='JSON overrides, e.g. {"post_frontdoor": 3.63}')
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)
    try:
        if args.generate_catalog:
            write_catalog(args.catalog)
            return 0
        if args.out is None:
            parser.error("--out is required for evaluation")
        if args.out.resolve() in {args.catalog.resolve(), CATALOG_PATH.resolve()}:
            parser.error("--out must be separate from the catalog")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("--timeout must be finite and positive")
        catalog = load_catalog(args.catalog)
        temperatures = temperature_map(args.temperature_map)
        scorer = mock_logprobs if args.offline_mock else LiveScorer(args.live_url, args.timeout)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))

    receipt = {
        "task_id": TASK_ID, "receipt_version": 1,
        "mode": "offline_mock" if args.offline_mock else "live_shadow",
        "fixture_version": catalog["version"], "fixture_sha256": catalog["fixture_sha256"],
        "scoring_endpoint": None if args.offline_mock else scorer.url,
        "temperature_map": temperatures,
        "decision_thresholds": {name: {"label": edge.threshold_label, "threshold": edge.threshold}
                                for name, edge in EDGES.items()},
        "gate_policy": {
            "min_flip_rate": MIN_FLIP_RATE, "min_flip_wilson_95_lower": MIN_FLIP_WILSON_LOWER,
            "monitor_flip_rate_below": MONITOR_FLIP_RATE,
            "min_inert_control_invariance_rate": MIN_INERT_INVARIANCE,
        },
        "probability_delta": "P(flipped_expected | flipped) - P(flipped_expected | base)",
    }
    try:
        receipt.update(evaluate(catalog, scorer, temperatures))
        receipt["status"] = "complete"
    except ValueError as exc:
        receipt.update(status="incomplete", verdict=None, error=str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
