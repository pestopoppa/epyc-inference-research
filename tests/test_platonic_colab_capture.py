import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("platonic_colab_capture", ROOT / "scripts/colab_prep/platonic_colab_capture.py")
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)
FACTS = ROOT / "scripts/colab_prep/data/platonic_facts_200x200.json"


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


@pytest.fixture(scope="module")
def ds():
    return json.loads(FACTS.read_text(encoding="utf-8"))


def test_counts_and_disjointness(ds):
    cal, ev = ds["cal"], ds["eval"]
    assert len(cal) == len(ev) == 200
    assert not {x["relation"] for x in cal} & {x["relation"] for x in ev}
    cs, es = {norm(x["subject"]) for x in cal}, {norm(x["subject"]) for x in ev}
    assert not cs & es
    assert len({x["id"] for x in cal + ev}) == 400
    assert all(x["answer"] for x in cal + ev)


def test_demos_clean(ds):
    all_subjects = {norm(x["subject"]) for x in ds["cal"] + ds["eval"]}
    rels = {x["relation"] for x in ds["cal"] + ds["eval"]}
    assert set(ds["demos"]) == rels
    seen = set()
    for rel, demos in ds["demos"].items():
        assert len(demos) == 3 and all(d["relation"] == rel for d in demos)
        subs = {norm(d["subject"]) for d in demos}
        assert len(subs) == 3 and not subs & all_subjects and not subs & seen
        seen |= subs


def test_sha_integrity(ds):
    payload = json.dumps({"cal": ds["cal"], "eval": ds["eval"]}, sort_keys=True, separators=(",", ":")).encode()
    h = hashlib.sha256(payload).hexdigest()
    assert h == ds["sha256"] == ds["metadata"]["items_sha256"]
    assert cap.load_dataset(FACTS)["sha256"] == h
    ds2 = json.loads(FACTS.read_text(encoding="utf-8"))
    ds2["eval"][0]["answer"] = "tampered"
    with pytest.raises(ValueError):
        cap._screen().validate_disjoint_splits(ds2)


def test_prompts_and_scoring(ds):
    prompts, sha = cap.build_prompts(ds)
    assert len(prompts["cal"]) == len(prompts["eval"]) == 200 and len(sha) == 64
    assert cap.build_prompts(ds)[1] == sha
    assert prompts["eval"][0][1].count("Assistant:") == 4
    f = {"answer": "He", "aliases": []}
    assert cap.score_answer("He\nblah", f) and not cap.score_answer("H", f) and not cap.score_answer("Helium", f)
    assert cap.score_answer("Boléro.", {"answer": "Bolero", "aliases": []})


def test_synthetic_dry_run(tmp_path):
    args = cap.parse_args(["--dry-run-synthetic", "--out-dir", str(tmp_path)])
    r = cap.run(args)
    assert r["status"] == "COMPLETE" and r["synthetic_fixture"] and r["passed"] is False
    assert r["g4_hours_spent"] <= 0.5 and r["g4_hours_cap_respected"]
    scr = r["per_layer"][str(r["primary_layer"])]["screen"]
    assert set(scr["controls"]) == set(cap._screen().CONTROLS)
    assert scr["passed"] and r["screen_gate_passed"] and not scr["stop_reasons"]
    assert scr["controls"]["full_rotation"]["paired_ci"][0] > 0
    sums = {k: v for v, k in (line.split("  ") for line in (tmp_path / "SHA256SUMS").read_text().splitlines())}
    assert set(sums) == {"activations.npz", "metadata.json", "receipt.json"}
    for name, digest in sums.items():
        assert cap.sha256_file(tmp_path / name) == digest


def test_cap_enforced(tmp_path):
    with pytest.raises(ValueError):
        cap.run(cap.parse_args(["--dry-run-synthetic", "--max-g4-hours", "0.6", "--out-dir", str(tmp_path)]))
    args = cap.parse_args(["--dry-run-synthetic", "--synthetic-cost-seconds", "10", "--out-dir", str(tmp_path)])
    r = cap.run(args)
    assert r["status"] == "ABORTED_WALLCLOCK_GUARD" and not r["passed"]
    assert r["g4_hours_spent"] <= 0.5 + 10 / 3600
