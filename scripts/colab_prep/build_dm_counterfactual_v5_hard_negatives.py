#!/usr/bin/env python3
"""Build the offline DM-LoRA v5 Colab dataset and audit it before publishing."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

if __package__:
    from . import colab_dm_transition_lora as transition
else:
    import colab_dm_transition_lora as transition

# Import after transition, which exposes the existing Colab helpers for sibling imports.
from colab_common import write_atomic  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
V4_DIR = Path("/mnt/raid0/llm/tmp/dm_lora_v4_counterfactual")
OUTPUT_DIR = Path("/mnt/raid0/llm/artifacts/dm_lora_v5_train")
FIXTURE = ROOT / "data/fixtures/td_dm_single_fact_sensitivity_v1.json"
MANIFEST = ROOT / "data/2026-12-28/dm_lora_v5_dataset_manifest.json"
PREFIX = "dm_counterfactual_v5"
FILES = {
    "train": f"{PREFIX}_dropin_train.jsonl",
    "val": f"{PREFIX}_dropin_val.jsonl",
    "hardneg_val": f"{PREFIX}_hardneg_val.jsonl",
}
V4_SHA256 = {
    "dm_counterfactual_v4_dropin_train.jsonl":
        "1e3228cd2477c83286257a448a4fe70f49f4f2d7f52fe061b2126ddb51b11e12",
    "dm_counterfactual_v4_dropin_val.jsonl":
        "ee9820535f135d078da7b3f2f25584fb650a7f645d4471f5069575fe51677fb1",
    "summary.json": "73d78abe9f29e8a583a0b13c2e6e56966ce6d1ab5a7f8debeeff30a26477b14a",
}
FIXTURE_SHA256 = "0180aff2f99bf225b93ad0aa211100c20af0b06a014440094ddfd252a44de762"
PAIR_COUNTS = {"train": 100, "hardneg_val": 40}
CUES = ("missing_artifact", "revision_mismatch", "unverified_evidence", "stale_revision")
LABEL_KEYS = {"finalize": "A", "reinvestigate": "B"}
TRAINER_SPLIT = {"train": "train", "val": "val", "hardneg_val": "val"}
FEATURE_KEYS = {"request", "candidate_answer", "answer_chars", "specialist"}
METADATA_KEYS = {"question_id", "group_key", "tier", "oracle_role", "role_attribution",
                 "sample_weight", "pair_id", "cue", "source_tag", "category",
                 "is_hard_negative"}
HARD_NEG_METADATA_KEYS = METADATA_KEYS | {"hard_negative_type", "failure_mode"}
ROW_KEYS = {"edge", "task_id", "features", "labels", "metadata", "split"}
PII_DIGITS = re.compile(rb"[0-9]{12,}")
SEED = 28


@dataclass(frozen=True)
class Scenario:
    request: str
    answer: str
    absent: str
    review: tuple[str, str]


# Each scenario supplies its own evidence vocabulary. Artifact and review substitutions
# have equal lengths so the native answer_chars feature cannot identify the label.
TRAIN_SCENARIOS = (
    Scenario(
        "Can the Juniper parser patch {case} ship? Use source {rev}; cite the corpus replay "
        "output and require a checked result before signing off.",
        "On {rev}, replay found {value} malformed directives and recovered at each newline. "
        "Replay output {artifact}; coverage {review}.",
        "unbundled", ("verified", "untested"),
    ),
    Scenario(
        "Clear the Larch ingress cutover {case} against config {rev} only with a captured "
        "route diff and a second engineer's review.",
        "Route diff {artifact} follows {rev}. During the drill, {value} prefixes migrated "
        "without a default route change. Peer review {review}.",
        "not filed", ("signed", "queued"),
    ),
    Scenario(
        "For Hawthorn parquet repair {case}, hand over a complete partition comparison "
        "for snapshot {rev}. Where is the comparison export?",
        "Snapshot {rev} agrees across {value} repaired partitions. Comparison scope "
        "{review}; export locator {artifact}.",
        "no object", ("complete", "fragment"),
    ),
    Scenario(
        "Please close Alder's service-account retirement {case} using policy {rev}. "
        "Closure requires a review of the revocation export and its storage reference.",
        "Revocation export: {artifact}. For policy {rev}, all {value} listed service accounts "
        "were disabled. Export review: {review}.",
        "unbundled", ("finished", "deferred"),
    ),
    Scenario(
        "Is the Rowan feature scaler {case} ready for batch scoring? Judge model card {rev} "
        "using a saved parity trace that covers every bucket.",
        "Parity scope {review}. The {rev} scorer stayed within tolerance in {value} buckets. "
        "Saved trace at {artifact}.",
        "not found", ("all rows", "spot run"),
    ),
    Scenario(
        "Release the Aspen accrual adjustment {case} once ledger {rev} has a checked "
        "tie-out sheet on file. Provide the sheet reference.",
        "Tie-out {artifact} balances the {value} postings for ledger {rev}, including "
        "the offsets. Reconciliation {review}.",
        "not filed", ("confirmed", "unchecked"),
    ),
    Scenario(
        "Log the Birch overnight sorting drill {case} for playbook {rev}. The handoff "
        "requires an accessible station log and witnessed timing.",
        "Timing {review}; the sequence from playbook {rev} cleared {value} totes inside "
        "the target window. Station log: {artifact}.",
        "no object", ("observed", "unproven"),
    ),
    Scenario(
        "Review the Cypress mobile bundle {case} at commit {rev}; attach the accessibility "
        "scan and confirm it exercised each screen before release.",
        "Scan attachment {artifact} belongs to {rev}. Focus order held across {value} "
        "screens. Screen coverage {review}.",
        "unbundled", ("full sweep", "spot check"),
    ),
    Scenario(
        "For Elm cold-storage recovery {case}, accept a restore transcript only for image "
        "{rev}, with a witnessed byte comparison and the transcript locator.",
        "Image {rev}: {value} segments restored and compared byte for byte. Witness "
        "status {review}; transcript locator {artifact}.",
        "not filed", ("attested", "awaiting"),
    ),
    Scenario(
        "Settle the Cedar tariff conversion {case} against schedule {rev} when the crosswalk "
        "file is available and someone has validated the rounding.",
        "Rounding review {review}. Crosswalk {artifact} maps {value} lines to schedule "
        "{rev} with no residual cents.",
        "no object", ("cleared", "pending"),
    ),
)
VAL_SCENARIOS = (
    Scenario(
        "I need the Sequoia font handoff {case} for package {rev}. Include the glyph "
        "proof location and confirm every script was inspected.",
        "Glyph proof at {artifact}. Package {rev} shaped {value} fallback glyphs as "
        "expected; inspection {review}.",
        "not found", ("all scripts", "one dialect"),
    ),
    Scenario(
        "Archive Magnolia's meter replay {case} after confirming the readback from "
        "firmware {rev}. Give me the retained oscilloscope capture.",
        "Scope capture {artifact} shows {value} stable pulses with firmware {rev}. "
        "Readback {review}.",
        "not saved", ("validated", "uncertain"),
    ),
    Scenario(
        "For Willow settlement run {case}, provide a stored reconciliation spool tied "
        "to worksheet {rev}, after review by the closing desk.",
        "Closing desk review {review}. Worksheet {rev} nets {value} transfers to "
        "zero per spool {artifact}.",
        "not saved", ("approved", "awaiting"),
    ),
    Scenario(
        "Please sign off Dogwood's queue replay {case} only for scheduler {rev}, "
        "with its recorded dequeue series and verified timing.",
        "Scheduler {rev} drained {value} queued items inside the latency envelope. "
        "Dequeue series {artifact}. Timing {review}.",
        "no series", ("certified", "unsettled"),
    ),
)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw) != digest:
        raise ValueError(f"Unexpected source SHA-256: {path}")
    return raw


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    for row in rows)


def parse_jsonl(raw):
    return [json.loads(line) for line in raw.splitlines()]


def generate_pairs():
    rng = random.Random(SEED)
    codes = iter(rng.sample(range(1000, 10000), sum(PAIR_COUNTS.values())))
    for split, scenarios in (("train", TRAIN_SCENARIOS), ("hardneg_val", VAL_SCENARIOS)):
        for scenario_idx, scenario in enumerate(scenarios):
            for case_idx in range(10):
                case = f"p{next(codes)}"
                cue = CUES[(scenario_idx * 10 + case_idx) % len(CUES)]
                revision = rng.randint(11, 39)
                track, other_track = rng.sample(("west", "east", "main"), 2)
                rev = f"{track}-{revision}"
                request = scenario.request.format(case=case, rev=rev)
                facts = {
                    "rev": rev, "artifact": f"ref/{case}", "review": scenario.review[0],
                    "value": rng.randint(8, 94),
                }
                field, alternate = {
                    "missing_artifact": ("artifact", scenario.absent),
                    "revision_mismatch": ("rev", f"{other_track}-{revision}"),
                    "unverified_evidence": ("review", scenario.review[1]),
                    "stale_revision": ("rev", f"{track}-{revision - 1:02d}"),
                }[cue]
                role = rng.choice(("coder_escalation", "architect_general"))
                answers = (scenario.answer.format(**facts),
                           scenario.answer.format(**{**facts, field: alternate}))
                # Distinct member QIDs keep (edge, task_id) unique under the Colab contract.
                members = rng.sample(("a", "b"), 2)
                rows = []
                for label, answer, member in zip(LABEL_KEYS, answers, members, strict=True):
                    qid = f"dm-v5-{case}-{member}"
                    is_hard_neg = label == "reinvestigate"
                    metadata = {
                        "question_id": qid,
                        "group_key": qid,
                        "tier": 3,
                        "oracle_role": role,
                        "role_attribution": {role: "synthetic"},
                        "sample_weight": 1.0,
                        "pair_id": f"dm-v5-{case}",
                        "cue": cue,
                        "source_tag": (
                            "dm_v5_hard_negative" if is_hard_neg else "dm_v5_positive_control"
                        ),
                        "category": (
                            f"hard_negative_{cue}" if is_hard_neg else f"positive_control_{cue}"
                        ),
                        "is_hard_negative": is_hard_neg,
                    }
                    if is_hard_neg:
                        metadata["hard_negative_type"] = cue
                        metadata["failure_mode"] = cue
                    rows.append({
                        "edge": "post_specialist",
                        "task_id": f"{qid}:{role}",
                        "split": TRAINER_SPLIT[split],
                        "features": {"request": request, "candidate_answer": answer,
                                     "answer_chars": len(answer), "specialist": role},
                        "labels": {"decision": label},
                        "metadata": metadata,
                    })
                yield split, cue, rows


def strings(value):
    """Walk every string-valued feature, including nested fixture and control fields."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def tokens(value):
    return tuple(re.findall(r"[^\W_]+", value.casefold()))


def text_index(states):
    exact, grams = set(), set()
    for state in states:
        fields = list(strings(state))
        for value in fields:
            exact.add(tokens(value))
        # Also cover boundary-spanning matches and serialized state with sorted keys.
        for value in (*fields, " ".join(fields),
                      " ".join(strings(dict(sorted(state.items())))),
                      json.dumps(state, sort_keys=True, ensure_ascii=False)):
            words = tokens(value)
            grams.update(zip(*(words[i:] for i in range(7))))
    return exact, grams


def fixture_states(fixture):
    pairs = fixture["pairs"]
    if len(pairs) != 400 or len({pair["id"] for pair in pairs}) != 400:
        raise ValueError("Expected 400 unique sensitivity pairs and 400 controls")
    states = [state for pair in pairs
              for state in (pair["base"], pair["flipped"], pair["control"]["state"])]
    if not all(isinstance(state, dict) and any(strings(state)) for state in states):
        raise ValueError("Malformed sensitivity state")
    return states


def audit(rows_by_split, generated, holdout, fixture):
    if (len(holdout) != 60 or len(set(holdout)) != 60
            or not all(isinstance(qid, str) and qid for qid in holdout)):
        raise ValueError("Expected 60 unique T4 holdout QIDs")
    qids = {}
    tasks = {}
    for split, rows in rows_by_split.items():
        qids[split], tasks[split] = set(), set()
        for row in rows:
            qid = row["metadata"]["question_id"]
            task = row["task_id"]
            key = row["edge"], task
            if (not isinstance(qid, str) or not qid or row["metadata"]["group_key"] != qid
                    or row["split"] != TRAINER_SPLIT[split] or key in tasks[split]
                    or task.split(":")[0] != qid.split(":")[0]):
                raise ValueError(f"Invalid record identity: {split}/{task}")
            qids[split].add(qid)
            tasks[split].add(key)
    overlap_t4 = len(set().union(*qids.values()) & set(holdout))
    overlap_splits = sum(len(qids[a] & qids[b]) for a, b in combinations(qids, 2))
    if overlap_t4 or overlap_splits:
        raise ValueError(f"QID leakage: T4={overlap_t4}, across splits={overlap_splits}")

    states = fixture_states(fixture)
    fixture_exact, fixture_grams = text_index(states)
    generated_exact, generated_grams = text_index(row["features"] for row in generated)
    exact = len(generated_exact & fixture_exact)
    grams = len(generated_grams & fixture_grams)
    if exact or grams:
        raise ValueError(f"Sensitivity text leakage: exact={exact}, 7-gram={grams}")

    fields = ("request", "candidate_answer")
    heldout_text = {tokens(row["features"][key]) for row in rows_by_split["hardneg_val"]
                    for key in fields}
    other_text = {tokens(row["features"][key]) for split in ("train", "val")
                  for row in rows_by_split[split] for key in fields if key in row["features"]}
    if heldout_text & other_text:
        raise ValueError("Hard-negative validation text overlaps train or v4 validation")
    return {
        "t4_holdout_qids_checked": len(holdout), "t4_holdout_overlap": overlap_t4,
        "pairwise_split_qid_overlap": overlap_splits, "sensitivity_pairs_checked": len(states) // 3,
        "sensitivity_controls_checked": len(states) // 3,
        "sensitivity_states_checked": len(states), "generated_rows_checked": len(generated),
        "sensitivity_exact_text_overlap": exact, "sensitivity_7gram_overlap": grams,
        "hardneg_val_exact_text_overlap": 0,
    }


def validate_pair(rows):
    good, bad = rows
    if (good["labels"] != {"decision": "finalize"}
            or bad["labels"] != {"decision": "reinvestigate"}
            or {k for k in FEATURE_KEYS if good["features"][k] != bad["features"][k]}
            != {"candidate_answer"}):
        raise ValueError("Counterfactual pair must flip only candidate evidence and decision")
    for row in rows:
        features, metadata = row["features"], row["metadata"]
        expected_meta = (
            HARD_NEG_METADATA_KEYS if row["labels"]["decision"] == "reinvestigate"
            else METADATA_KEYS
        )
        if (set(row) != ROW_KEYS or set(features) != FEATURE_KEYS
                or set(metadata) != expected_meta or row["edge"] != "post_specialist"
                or features["answer_chars"] != len(features["candidate_answer"])
                or row["task_id"] != f"{metadata['question_id']}:{features['specialist']}"
                or metadata["sample_weight"] != 1.0):
            raise ValueError(f"Invalid generated post_specialist schema: {row['task_id']}")
        prefix, keys = transition.render_native_knowline_example(
            row["edge"], features, row["labels"],
        )
        state = json.loads(prefix.split("STATE:\n", 1)[1].split("\n\nQUESTION SEQUENCE:", 1)[0])
        if state != features or keys != [("\ndecision: ", LABEL_KEYS[row["labels"]["decision"]])]:
            raise ValueError(f"Unexpected rendering: {row['task_id']}")


def counts(rows):
    labels = defaultdict(Counter)
    for row in rows:
        for question, label in row["labels"].items():
            labels[f"{row['edge']}.{question}"][label] += 1
    return {
        "rows": len(rows),
        "qids": len({row["metadata"]["question_id"] for row in rows}),
        "edges": Counter(row["edge"] for row in rows),
        "labels": dict(labels),
    }


def build(v4_dir=V4_DIR, fixture_path=FIXTURE, output_dir=OUTPUT_DIR, manifest_path=MANIFEST):
    source = {name: read_pinned(v4_dir / name, digest) for name, digest in V4_SHA256.items()}
    v4_summary = json.loads(source["summary.json"])
    fixture = json.loads(read_pinned(fixture_path, FIXTURE_SHA256))
    base = {split: source[f"dm_counterfactual_v4_dropin_{split}.jsonl"] for split in ("train", "val")}
    base_rows = {split: parse_jsonl(raw) for split, raw in base.items()}
    if not base["train"].endswith(b"\n"):
        raise ValueError("Expected newline-terminated v4 train JSONL")

    additions = {split: [] for split in PAIR_COUNTS}
    cue_counts = {split: Counter() for split in PAIR_COUNTS}
    for split, cue, pair in generate_pairs():
        validate_pair(pair)
        cue_counts[split][cue] += 1
        additions[split].extend(pair)
    for split, n_pairs in PAIR_COUNTS.items():
        if (cue_counts[split] != dict.fromkeys(CUES, n_pairs // len(CUES))
                or len({r["metadata"]["question_id"] for r in additions[split]}) != 2 * n_pairs):
            raise ValueError(f"Expected {n_pairs} distinct, cue-balanced pairs in {split}")

    # Shuffle training row order after assigning each pair wholly to one split.
    random.Random(SEED).shuffle(additions["train"])
    rows = {
        "train": base_rows["train"] + additions["train"],
        "val": base_rows["val"],
        "hardneg_val": additions["hardneg_val"],
    }
    holdout = v4_summary["t4_holdout_qids"]
    receipt = audit(rows, additions["train"] + additions["hardneg_val"], holdout, fixture)
    receipt.update({"native_rendered_rows": receipt["generated_rows_checked"],
                    "v4_train_prefix_byte_identical": True, "v4_val_byte_identical": True,
                    "manifest_digit_runs": 0})
    payloads = {
        FILES["train"]: base["train"] + jsonl_bytes(additions["train"]),
        FILES["val"]: base["val"],
        FILES["hardneg_val"]: jsonl_bytes(additions["hardneg_val"]),
    }
    common = {
        "version": "dm_counterfactual_v5_hard_negatives",
        "base_model": "PelaAI/KnowLine-4B-Gen5.5",
        "seed": SEED,
        "files": FILES,
        "counts": {split: counts(records) for split, records in rows.items()},
        "v4_train_counts": counts(base_rows["train"]),
        "added_pairs_by_cue": cue_counts,
        "sources_sha256": {**V4_SHA256, FIXTURE.name: FIXTURE_SHA256},
        "anti_leakage": receipt,
    }
    digests = {name: sha256(raw) for name, raw in payloads.items()}
    payloads["summary.json"] = json_bytes({
        **common, "prefix": f"{PREFIX}_dropin", "sha256": digests,
        "t4_holdout_qids": holdout, "t4_holdout_overlap": receipt["t4_holdout_overlap"],
    })
    digests = {**digests, "summary.json": sha256(payloads["summary.json"])}
    manifest = json_bytes({**common, "bundle_path": str(output_dir), "dataset_sha256": digests})
    if len(manifest) >= 20_000 or PII_DIGITS.search(manifest):
        raise ValueError("Manifest exceeds size limit or contains a long digit run")
    payloads["SHA256SUMS"] = "".join(
        f"{digest}  {name}\n" for name, digest in sorted(digests.items())
    ).encode()

    for name, raw in payloads.items():
        write_atomic(output_dir / name, raw)
    write_atomic(manifest_path, manifest)
    return common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-dir", type=Path, default=V4_DIR)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    build(args.v4_dir, args.fixture, args.output_dir, args.manifest)


if __name__ == "__main__":
    main()
