"""Offline regression and leakage checks for the staged DM-LoRA v5 Colab bundle."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import hashlib
import json
import re

import pytest

from scripts.colab_prep import build_dm_counterfactual_v5_hard_negatives as builder
from scripts.colab_prep import colab_dm_counterfactual_v4_lora as trainer
from scripts.colab_prep.colab_dm_transition_lora import render_native_knowline_example

BASE_TRAIN = "dm_counterfactual_v4_dropin_train.jsonl"
BASE_VAL = "dm_counterfactual_v4_dropin_val.jsonl"


def load_rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dm-v5")
    output, manifest_path = tmp / "bundle", tmp / "manifest.json"
    builder.build(output_dir=output, manifest_path=manifest_path)
    payloads = {p.name: p.read_bytes() for p in output.iterdir()}
    data = {split: load_rows(payloads[name]) for split, name in builder.FILES.items()}
    manifest = json.loads(manifest_path.read_bytes())
    summary = json.loads(payloads["summary.json"])
    return output, payloads, data, manifest_path, manifest, summary


def test_v4_byte_preservation_and_exact_counts(bundle):
    _, payloads, data, _, manifest, _ = bundle
    train = (builder.V4_DIR / BASE_TRAIN).read_bytes()
    val = (builder.V4_DIR / BASE_VAL).read_bytes()
    v4_rows = load_rows(train)
    assert payloads[builder.FILES["train"]].startswith(train)
    assert payloads[builder.FILES["val"]] == val
    assert data["train"][:2437] == v4_rows
    for rows, expected in (
        (v4_rows, (2437, 542, 520, 294)),
        (data["train"], (2637, 742, 620, 394)),
        (data["val"], (437, 96, 91, 58)),
        (data["hardneg_val"], (80, 80, 40, 40)),
    ):
        labels = Counter(r["labels"]["decision"] for r in rows if r["edge"] == "post_specialist")
        assert (len(rows), len(qids(rows)), labels["finalize"], labels["reinvestigate"]) == expected

    for split, rows in data.items():
        stats = manifest["counts"][split]
        assert stats["rows"] == len(rows)
        assert stats["qids"] == len(qids(rows))
        assert stats["edges"] == Counter(r["edge"] for r in rows)
        label_counts = defaultdict(Counter)
        for row in rows:
            for head, label in row["labels"].items():
                label_counts[f"{row['edge']}.{head}"][label] += 1
        assert stats["labels"] == label_counts


def qids(rows):
    return {row["metadata"]["question_id"] for row in rows}


def generated_splits(data):
    return {"train": data["train"][2437:], "hardneg_val": data["hardneg_val"]}


def test_qid_split_and_t4_isolation(bundle):
    _, _, data, _, _, summary = bundle
    holdout = set(json.loads((builder.V4_DIR / "summary.json").read_bytes())["t4_holdout_qids"])
    assert len(holdout) == 60
    assert set(summary["t4_holdout_qids"]) == holdout
    for a, b in combinations([*(qids(rows) for rows in data.values()), holdout], 2):
        assert a.isdisjoint(b)

    generated = generated_splits(data)
    cases = [{qid.rsplit("-", 1)[0] for qid in qids(rows)} for rows in generated.values()]
    assert cases[0].isdisjoint(cases[1])


@pytest.mark.parametrize(("split", "expected_pairs"), [("train", 100), ("hardneg_val", 40)])
def test_every_pair_renders_with_v4_schema(bundle, split, expected_pairs):
    _, _, data, _, manifest, _ = bundle
    rows = generated_splits(data)[split]
    reference = next(row for row in data["train"][:2437]
                     if row["edge"] == "post_specialist" and "sample_weight" in row["metadata"])
    groups = defaultdict(list)
    for row in rows:
        meta, features = row["metadata"], row["features"]
        qid = meta["question_id"]
        assert row.keys() == reference.keys()
        assert features.keys() == reference["features"].keys()
        assert row["labels"].keys() == reference["labels"].keys()
        expected_meta = (
            builder.HARD_NEG_METADATA_KEYS if row["labels"]["decision"] == "reinvestigate"
            else builder.METADATA_KEYS
        )
        assert meta.keys() == expected_meta
        assert (reference["metadata"].keys() - {"ekfac_disposition"}).issubset(meta.keys())
        if row["labels"]["decision"] == "reinvestigate":
            assert meta["is_hard_negative"] is True
            assert meta["hard_negative_type"] == meta["failure_mode"] == meta["cue"]
            assert meta["source_tag"] == "dm_v5_hard_negative"
        else:
            assert meta["is_hard_negative"] is False
            assert meta["source_tag"] == "dm_v5_positive_control"
            assert meta["category"] == f"positive_control_{meta['cue']}"
        assert meta["group_key"] == qid
        assert row["task_id"] == f"{qid}:{features['specialist']}"
        assert type(features["answer_chars"]) is int
        assert features["answer_chars"] == len(features["candidate_answer"])
        assert meta["sample_weight"] == 1.0
        assert row["split"] == ("train" if split == "train" else "val")
        state, answers = render_native_knowline_example(
            row["edge"], features, row["labels"], questions=trainer.QUESTIONS,
        )
        assert json.loads(state.split("STATE:\n", 1)[1].split("\n\n", 1)[0]) == features
        expected_key = {"finalize": "A", "reinvestigate": "B"}[row["labels"]["decision"]]
        assert answers == [("\ndecision: ", expected_key)]
        groups[qid.rsplit("-", 1)[0]].append(row)
    assert len(groups) == expected_pairs
    for pair in groups.values():
        assert len(pair) == 2
        assert {r["labels"]["decision"] for r in pair} == {"finalize", "reinvestigate"}
        a, b = [r["features"] for r in pair]
        assert {field for field in a if a[field] != b[field]} == {"candidate_answer"}
    assert manifest["added_pairs_by_cue"][split] == dict.fromkeys(
        ("missing_artifact", "revision_mismatch", "unverified_evidence", "stale_revision"),
        expected_pairs // 4,
    )


def normalized(text):
    return "".join(c if c.isalnum() else " " for c in text.casefold()).split()


def texts(state):
    values = [value for value in state.values() if isinstance(value, str)]
    ordered = [v for _, v in sorted(state.items()) if isinstance(v, str)]
    return [*values, " ".join(values), " ".join(ordered),
            json.dumps(state, sort_keys=True, ensure_ascii=False)]


def signatures(states):
    exact, grams = set(), set()
    for state in states:
        for i, text in enumerate(texts(state)):
            words = normalized(text)
            if i < len(texts(state)) - 3:
                exact.add(tuple(words))
            grams.update(tuple(words[start:start + 7]) for start in range(len(words) - 6))
    return exact, grams


def test_sensitivity_fixture_isolation_across_all_states(bundle):
    _, _, data, _, manifest, _ = bundle
    sensitivity = json.loads(builder.FIXTURE.read_bytes())["pairs"]
    assert len(sensitivity) == 400
    assert len({p["id"] for p in sensitivity}) == 400
    features = [s for p in sensitivity for s in (p["base"], p["flipped"], p["control"]["state"])]
    assert len(features) == 1200
    generated = [row for rows in generated_splits(data).values() for row in rows]
    fixture_exact, fixture_grams = signatures(features)
    new_exact, new_grams = signatures(row["features"] for row in generated)
    assert new_exact.isdisjoint(fixture_exact)
    assert new_grams.isdisjoint(fixture_grams)

    hardneg_fields = {tuple(normalized(r["features"][k]))
                      for r in data["hardneg_val"] for k in ("request", "candidate_answer")}
    assert hardneg_fields.isdisjoint(
        tuple(normalized(r["features"][k]))
        for r in data["train"] + data["val"] for k in ("request", "candidate_answer")
        if k in r["features"]
    )
    receipt = manifest["anti_leakage"]
    assert receipt["sensitivity_pairs_checked"] == receipt["sensitivity_controls_checked"] == 400
    assert receipt["sensitivity_states_checked"] == 1200
    assert receipt["generated_rows_checked"] == receipt["native_rendered_rows"] == 280
    assert receipt["t4_holdout_qids_checked"] == 60
    for field in ("t4_holdout_overlap", "pairwise_split_qid_overlap",
                  "sensitivity_exact_text_overlap", "sensitivity_7gram_overlap",
                  "hardneg_val_exact_text_overlap", "manifest_digit_runs"):
        assert receipt[field] == 0


def test_manifest_checksums_and_colab_reader(bundle):
    output, payloads, _, manifest_path, manifest, summary = bundle
    expected = {name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()
                if name != "SHA256SUMS"}
    assert manifest["dataset_sha256"] == expected
    assert summary["sha256"] == {name: expected[name] for name in builder.FILES.values()}
    assert payloads["SHA256SUMS"].decode().splitlines() == [
        f"{expected[name]}  {name}" for name in sorted(expected)
    ]
    assert len(manifest_path.read_bytes()) < 20_000
    assert not re.search(rb"(?<![0-9])[0-9]{12,19}(?![0-9])", manifest_path.read_bytes())
    staged_manifest = json.loads(builder.MANIFEST.read_bytes())
    assert staged_manifest == {**manifest, "bundle_path": str(builder.OUTPUT_DIR)}
    assert {p.name: p.read_bytes() for p in builder.OUTPUT_DIR.iterdir()} == payloads

    data, hashes = trainer.read_dataset(output)
    assert len(data["post_specialist"]["train"]) == 1014
    assert len(data["post_specialist"]["val"]) == 149
    assert hashes == expected


@pytest.mark.parametrize("kind", ["exact_control", "normalized_flipped_7gram", "t4_qid", "split_qid"])
def test_leakage_aborts_before_writing(kind, tmp_path, monkeypatch):
    make_pairs = builder.generate_pairs
    fixture = json.loads(builder.FIXTURE.read_bytes())
    pair = fixture["pairs"][0]
    v4_summary = json.loads((builder.V4_DIR / "summary.json").read_bytes())
    v4_val = load_rows((builder.V4_DIR / BASE_VAL).read_bytes())

    def leaking_pairs():
        split, cue, rows = next(make_pairs())
        rows = deepcopy(rows)
        if kind == "exact_control":
            for row in rows:
                row["features"]["request"] = pair["control"]["state"]["request_id"]
        elif kind == "normalized_flipped_7gram":
            seven = normalized(pair["flipped"]["request"])[:7]
            for row in rows:
                row["features"]["request"] = "Synthetic prefix. " + " / ".join(seven).upper()
        else:
            row = rows[0]
            qid = (v4_summary["t4_holdout_qids"][0] if kind == "t4_qid"
                   else v4_val[0]["metadata"]["question_id"])
            row["metadata"].update(question_id=qid, group_key=qid)
            row["task_id"] = f"{qid}:{row['features']['specialist']}"
        yield split, cue, rows
        yield from list(make_pairs())[1:]

    monkeypatch.setattr(builder, "generate_pairs", leaking_pairs)
    output, manifest = tmp_path / "bundle", tmp_path / "manifest.json"
    expected = {
        "exact_control": "Sensitivity text leakage: exact=[1-9]",
        "normalized_flipped_7gram": "Sensitivity text leakage: exact=0, 7-gram=[1-9]",
        "t4_qid": "QID leakage: T4=1, across splits=0",
        "split_qid": "QID leakage: T4=0, across splits=1",
    }
    with pytest.raises(ValueError, match=expected[kind]):
        builder.build(output_dir=output, manifest_path=manifest)
    assert not output.exists()
    assert not manifest.exists()


def test_refuses_unpinned_fixture_before_writing(tmp_path):
    fixture = tmp_path / "fixture.json"
    fixture.write_bytes(builder.FIXTURE.read_bytes() + b"\n")
    output, manifest = tmp_path / "bundle", tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="Unexpected source SHA-256"):
        builder.build(fixture_path=fixture, output_dir=output, manifest_path=manifest)
    assert not output.exists()
    assert not manifest.exists()
