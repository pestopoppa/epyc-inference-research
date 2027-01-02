"""Tests for T4-v1.3 candidate distillation (offline, frozen v1.2 parent)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "distill_t4_v13", ROOT / "scripts" / "t4" / "distill_t4_v13_candidates.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

ARCHS = {"research_intake_synthesis", "fanout_dispatch_hygiene",
         "production_cutover_forensics"}
REQUIRED = {"task_id", "archetype", "topic", "difficulty", "source_kind",
            "split", "prompt", "gold_rubric"}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_v12_manifest_exact_and_unchanged_by_build():
    assert _sha(mod.V12) == mod.V12_SHA256
    mod.build()
    assert _sha(mod.V12) == mod.V12_SHA256


def test_no_v12_ids_in_candidate(tmp_path):
    v12 = json.loads(mod.V12.read_bytes())
    assert v12["n_tasks"] == 179 and len(v12["by_archetype"]) == 6
    manifest, receipt = mod.build()
    assert not set(v12["task_ids"]) & set(manifest["task_ids"])
    assert receipt["v12_id_overlap"] == 0 and receipt["v12_unchanged"]
    assert all(i.startswith("t4v13_") for i in manifest["task_ids"])


def test_archetypes_schema_and_split_deterministic():
    m1, _ = mod.build()
    m2, _ = mod.build()
    assert m1 == m2
    assert set(m1["by_archetype"]) == ARCHS
    assert m1["n_tasks"] >= 24 and len(set(m1["task_ids"])) == m1["n_tasks"]
    for n in m1["by_archetype"].values():
        assert n >= 8
    for t in m1["tasks"]:
        assert REQUIRED <= set(t)
        assert t["split"] in {"dev", "held_out"}
        assert t["gold_rubric"] and t["prompt"]
    for a in ARCHS:
        splits = {t["split"] for t in m1["tasks"] if t["archetype"] == a}
        assert splits == {"dev", "held_out"}


def test_redaction_clean_and_catches_injected_leaks():
    manifest, receipt = mod.build()
    assert receipt["leak_count"] == 0
    assert mod.scan_text(json.dumps(manifest)) == {}
    fake = {
        "github_token": "ghp_" + "a1B2" * 6,
        "hf_token": "hf_" + "Zx9" * 9,
        "api_key": "sk-" + "abcd1234" * 3,
        "aws_key": "AKIA" + "ABCDEFGHIJKLMNOP",
        "home_dir": "/home/someuser/x",
        "email": "someone@example.com",
        "bearer": "Authorization: Bearer " + "q" * 24,
        "kv_secret": "password=" + "hunter2hunter2",
        "private_key": "-----BEGIN " + "RSA PRIVATE KEY-----",
        "raid_path": "/mnt/raid0/llm/foo",
    }
    for name, text in fake.items():
        assert name in mod.scan_text(text), name


def test_emitted_files_match_generator(tmp_path):
    mp, rp = tmp_path / "m.json", tmp_path / "r.json"
    assert mod.main(["--manifest-out", str(mp), "--receipt-out", str(rp)]) == 0
    receipt = json.loads(rp.read_text())
    assert receipt["candidate_manifest_sha256"] == _sha(mp)
    assert mod.scan_text(mp.read_text() + rp.read_text()) == {}
    assert _sha(mod.V12) == mod.V12_SHA256
