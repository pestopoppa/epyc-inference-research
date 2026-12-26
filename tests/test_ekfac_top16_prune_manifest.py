"""Validate the EK-FAC top-16 DM-LoRA v4 prune manifest."""
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data" / "s4-colab-wave7-t2-knowline"
M = json.loads((D / "ekfac_top16_dm_lora_v4_prune_manifest.json").read_text())
SRC = json.loads((D / "KNOWLINE-LAPLACE-EKFAC-1.json").read_text())
DISP = {"PRUNE_MISLABELED", "PRUNE_EXTREME_OUTLIER", "REVIEW_OR_DOWNWEIGHT", "KEEP_HARD_VALID"}


def test_schema_and_provenance():
    assert M["schema"] == "epyc.dm_lora_v4.ekfac_prune_manifest.v1"
    assert M["sign_agreement"] == "16/16"
    key = "dm_counterfactual_v3_dropin_train.jsonl"
    assert M["source_train_sha256"] == SRC["inputs_sha256"][key]
    assert isinstance(M["damping_spearman"], float)


def test_rows_match_flagged():
    flagged = SRC["influence"]["flagged"]
    rows = M["audited_rows"]
    assert len(rows) == 16
    for r, f in zip(rows, flagged):
        assert (r["sample_index"], r["task_id"], r["edge"]) == (
            f["sample_index"], f["task_id"], f["edge"])
        assert r["ekfac_score"] == round(f["score"], 4)
        assert r["disposition"] in DISP
        assert r["rationale"]


def test_prune_keys_consistent():
    exp = [{"task_id": r["task_id"], "edge": r["edge"]}
           for r in M["audited_rows"] if r["disposition"].startswith("PRUNE")]
    assert M["prune_keys"] == exp and exp


def test_sha256sums():
    sums = {}
    for line in (D / "SHA256SUMS").read_text().splitlines():
        h, n = line.split(None, 1)
        sums[n.strip().lstrip("./")] = h
    for n in ("ekfac_top16_dm_lora_v4_prune_manifest.json", "ekfac_top16_audit.md"):
        assert sums[n] == hashlib.sha256((D / n).read_bytes()).hexdigest()
