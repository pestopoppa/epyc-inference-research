"""Validate AMD-AI-LAB-TRACE-RECEIPTS-1."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "data/c26-campaign-20261130/AMD-AI-LAB-TRACE-RECEIPTS-1.json"
MANIFEST = Path("/mnt/raid0/llm/state/retained-traces/amd-ai-lab-20261206/MANIFEST.json")
HEX64 = re.compile(r"[0-9a-f]{64}")
SHA40 = re.compile(r"[0-9a-f]{40}")
KEYS = {"source_path", "retained_path", "bytes", "sha256", "retained_bytes", "retained_sha256",
        "kernel_trace", "commit_sha", "commit_evidence", "commit_resolution_note", "lever_row",
        "lever_id", "lever_commit_sha", "lever_match", "role"}


def _doc():
    return json.loads(RECEIPT.read_text())


def test_all_107_manifest_traces_accounted():
    man = [x for x in json.loads(MANIFEST.read_text())["files"] if x["kernel_trace"]]
    doc = _doc()
    assert len(man) == 107 == doc["kernel_trace_count"] == len(doc["traces"])
    assert {x["source"] for x in man} == {t["source_path"] for t in doc["traces"]}
    by = {x["source"]: x for x in man}
    for t in doc["traces"]:
        m = by[t["source_path"]]
        assert (t["bytes"], t["sha256"], t["retained_bytes"]) == (m["bytes"], m["sha256"], m["retained_bytes"])
        assert t["retained_path"].endswith(m["retained"]) and t["kernel_trace"] is True


def test_sha256_format_and_roles():
    for t in _doc()["traces"]:
        assert HEX64.fullmatch(t["sha256"])
        assert t["retained_sha256"] is None or HEX64.fullmatch(t["retained_sha256"])
        assert t["role"] in {"before", "after", "single", "diagnostic"}
        assert set(KEYS) <= set(t)


def test_no_fabricated_commit_shas():
    import subprocess
    for t in _doc()["traces"]:
        if t["commit_sha"] is None:
            assert t["commit_resolution_note"]
        else:
            assert SHA40.fullmatch(t["commit_sha"]) and t["commit_evidence"]
            llama = Path("/mnt/raid0/llm/llama.cpp")
            if llama.exists():
                r = subprocess.run(["git", "-C", str(llama), "cat-file", "-e", t["commit_sha"] + "^{commit}"])
                assert r.returncode == 0, t["commit_sha"]


def test_wave5_ink2_pair_present():
    pairs = {p["pair_id"]: p for p in _doc()["complete_before_after_pairs"]}
    p = pairs["wave5-ink2-compact-fusion"]
    assert p["before"]["traces"][0].endswith("w5_ink2_trace_off/3124826_kernel_trace.csv")
    assert p["after"]["traces"][0].endswith("w5_ink2_trace_on/3125102_kernel_trace.csv")
    assert p["before"]["commit_sha"].startswith("cc512e8cd")
    assert p["before"]["stats"]["dispatch_count"] == 122555
    assert p["after"]["stats"]["dispatch_count"] == 114280


def test_deterministic_schema():
    text = RECEIPT.read_text()
    doc = json.loads(text)
    assert text == json.dumps(doc, indent=2, sort_keys=True) + "\n"
    assert doc["schema"] == "amd-ai-lab.trace-receipts.v1"
    paths = [t["source_path"] for t in doc["traces"]]
    assert paths == sorted(paths)
