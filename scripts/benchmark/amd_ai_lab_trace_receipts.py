#!/usr/bin/env python3
"""AMD-AI-LAB-TRACE-RECEIPTS-1: map the 107 retained rocprof kernel traces to commits/levers.

Reads the retained MANIFEST (no trace copying), catalog levers and llama.cpp git history.
A commit_sha is only emitted when it is literally present in the trace path (resolved
against git) or explicitly cited by a progress log; otherwise it is null with a note.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import re
import subprocess
import sys
from pathlib import Path

RETAINED_ROOT = Path("/mnt/raid0/llm/state/retained-traces/amd-ai-lab-20261206")
VIEW = Path("/mnt/raid0/llm/views/epyc-root-main")
CATALOG = VIEW / "dashboard/static/amd-ai-lab/data/catalog.json"
LLAMA = Path("/mnt/raid0/llm/llama.cpp")
OUT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261130/AMD-AI-LAB-TRACE-RECEIPTS-1.json"
TMP_PREFIX = "/mnt/raid0/llm/tmp/"

# Path-embedded hash fragments -> resolved via git rev-parse (never invented).
SHA_RE = re.compile(r"(?<![0-9a-f])([0-9a-f]{9})(?![0-9a-f])")
SHA_EXTRA = {"e2a55": "np4_e2a55", "1a779": "1a779556a"}
# Wave number -> catalog lever step (path-name based; commit stays a separate field).
WAVE_STEPS = {5: "Wave 5 (Ink2+35g)", 6: "Wave 6 (b10863)", 7: "Wave 7 (b10866)",
              8: "Wave 8 (b10868)", 9: "Wave 9b (b10873)", 21: "C27-r7-GPU (S1 Wave 21)",
              22: "C27-r8-GPU (S1 Wave 22)", 23: "C27-r9-GPU (S1 Wave 23)",
              24: "C27-r10-GPU (S1 Wave 24)", 25: "C27-r11-GPU (Wave 25)"}
for _n in range(10, 21):
    WAVE_STEPS[_n] = "S1 Waves 10–20 (159cd237e)"
BEFORE = ("_off", "rl0", "w31j0", "/base/", "_base", "prof_q4_off")
AFTER = ("_on", "rl1", "w31j1", "/cand", "_cand", "candidate")
# Explicit complete before/after pairs: key -> (before_rel, after_rel, note)
PAIRS = {
    "wave5-ink2-compact-fusion": (
        "c26-campaign-20261130/w5_ink2_trace_off/3124826_kernel_trace.csv",
        "c26-campaign-20261130/w5_ink2_trace_on/3125102_kernel_trace.csv",
        "INK2-MMID-COMPACT-FUSION-1 (4fbe174d2) ABBA trace; progress 2026-12-01.md:1736 cites C27-r6 cc512e8cd"),
    "wave14-b-fix-q4": (
        "s1-q4-fuse/wave14_b_fix_gate/prof_q4_off/2676896_kernel_trace.csv",
        "s1-q4-fuse/wave14_b_fix_gate/prof_q4_on/2675823_kernel_trace.csv", ""),
    "wave17-e-q36": (
        "s1-q4-fuse/wave17_e_gate/prof_q36_off/3078115_kernel_trace.csv",
        "s1-q4-fuse/wave17_e_gate/prof_q36_on/3078264_kernel_trace.csv", ""),
    "wave32-a-np4-1k-w31j": (
        "s1-q4-fuse/wave32_a_rocprof_97163a1a5/np4_1k_w31j0_kernel_trace.csv",
        "s1-q4-fuse/wave32_a_rocprof_97163a1a5/np4_1k_w31j1_kernel_trace.csv", ""),
    "rp3-a3b-n8-rl": (
        "c26-campaign-20261130/tmp_rp3_a3b_n8_rl0/1540567_kernel_trace.csv",
        "c26-campaign-20261130/tmp_rp3_a3b_n8_rl1/1540645_kernel_trace.csv", ""),
    "rp3-q38fn-n10-rl": (
        "c26-campaign-20261130/tmp_rp3_q38fn_n10_rl0/1540941_kernel_trace.csv",
        "c26-campaign-20261130/tmp_rp3_q38fn_n10_rl1/1541527_kernel_trace.csv", ""),
}
# Commits cited by progress logs for specific traces (relative-path prefix -> (sha-prefix, evidence)).
LOG_COMMITS = {
    "c26-campaign-20261130/w5_ink2_trace_": (
        "cc512e8cd", "progress/2026-12/2026-12-01.md:1736 (Wave 5 Ink2 compact fusion ABBA on C27-r6 cc512e8cd/10860)"),
}


def git_resolve(prefix: str) -> str | None:
    r = subprocess.run(["git", "-C", str(LLAMA), "rev-parse", "--verify", "-q", prefix + "^{commit}"],
                       capture_output=True, text=True)
    out = r.stdout.strip()
    return out if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", out) else None


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def trace_stats(p: Path) -> dict:
    n = 0
    busy = 0
    first = last = None
    with lzma.open(p, "rt") as f:
        hdr = next(f).strip().replace('"', "").split(",")
        si, ei = hdr.index("Start_Timestamp") - len(hdr), hdr.index("End_Timestamp") - len(hdr)  # kernel names may contain commas
        for line in f:
            if not line.startswith('"KERNEL_DISPATCH"'):
                continue
            parts = line.split(",")
            s, e = int(parts[si]), int(parts[ei])
            n += 1
            busy += e - s
            first = s if first is None or s < first else first
            last = e if last is None or e > last else last
    return {"dispatch_count": n, "kernel_gpu_ms": round(busy / 1e6, 3),
            "wall_span_ms": round(((last - first) / 1e6) if n else 0.0, 3)}


def wave_of(rel: str) -> int | None:
    for part in rel.split("/")[1:3]:
        m = re.match(r"(?:wave|w)(\d+)(?!\d*v)", part)
        if m and not part.startswith("wave78") and not part.startswith("w78"):
            return int(m.group(1))
    if "/w5_ink2_trace_" in rel:
        return 5
    return None


def main() -> int:
    manifest = json.loads((RETAINED_ROOT / "MANIFEST.json").read_text())
    traces = [x for x in manifest["files"] if x["kernel_trace"]]
    catalog = json.loads(CATALOG.read_text())
    levers = {lv["step"]: lv for lv in catalog["levers"]}
    entries = []
    for x in sorted(traces, key=lambda t: t["source"]):
        rel = x["source"][len(TMP_PREFIX):]
        rpath = RETAINED_ROOT / x["retained"]
        e = {
            "source_path": x["source"], "retained_path": str(rpath), "bytes": x["bytes"],
            "sha256": x["sha256"], "retained_bytes": x["retained_bytes"],
            "retained_sha256": sha256_file(rpath) if rpath.exists() else None, "kernel_trace": True,
        }
        # commit
        sha, note, src = None, None, None
        for pre, (cp, ev) in LOG_COMMITS.items():
            if rel.startswith(pre):
                sha, src = git_resolve(cp), ev
        if sha is None:
            for frag in {m for m in SHA_RE.findall(rel)} | {k for k, v in SHA_EXTRA.items() if v in rel}:
                if (r := git_resolve(frag)):
                    sha, src = r, f"hash fragment '{frag}' embedded in source path, resolved in llama.cpp git"
                    break
        if sha is None:
            note = ("No commit hash in path, catalog row or progress log tied to this trace; "
                    "wave dir name alone is not a commit")
        e.update(commit_sha=sha, commit_evidence=src, commit_resolution_note=note)
        # lever
        w = wave_of(rel)
        step = WAVE_STEPS.get(w) if w is not None else None
        lev = levers.get(step) if step else None
        e["lever_row"] = step if lev else None
        e["lever_id"] = slug(step) if lev else None
        e["lever_commit_sha"] = (git_resolve(lev["commit"].split("-")[0]) if lev else None)
        e["lever_match"] = "path-wave-number" if lev else None
        # role
        low = "/" + rel.lower()
        if any(t in low for t in BEFORE) and not any(t in low for t in ("_on",)):
            role = "before"
        elif any(t in low for t in AFTER):
            role = "after"
        elif lev:
            role = "single"
        else:
            role = "diagnostic"
        e["role"] = role
        e["_rel"] = rel
        entries.append(e)
    by_rel = {e["_rel"]: e for e in entries}
    pairs = []
    for key, (b, a, why) in sorted(PAIRS.items()):
        be, ae = by_rel[b], by_rel[a]
        be["role"], ae["role"] = "before", "after"
        bs, as_ = trace_stats(Path(be["retained_path"])), trace_stats(Path(ae["retained_path"]))
        d = lambda k: (round((as_[k] - bs[k]) / bs[k] * 100, 2) if bs[k] else None)  # noqa: E731
        pairs.append({
            "pair_id": key, "lever_row": ae["lever_row"], "lever_id": ae["lever_id"], "note": why or None,
            "before": {"traces": [be["source_path"]], "commit_sha": be["commit_sha"], "stats": bs},
            "after": {"traces": [ae["source_path"]], "commit_sha": ae["commit_sha"], "stats": as_},
            "delta_pct": {"dispatch_count": d("dispatch_count"), "kernel_gpu_ms": d("kernel_gpu_ms")},
            "commit_resolution_note": None if be["commit_sha"] and ae["commit_sha"] else
            "before/after commit not recoverable from path/log; see per-trace entries",
        })
    paired = {t for pr in pairs for side in ("before", "after") for t in pr[side]["traces"]}
    for e in entries:
        if e["role"] in ("before", "after") and e["source_path"] not in paired:
            e["role"] = "single" if e["lever_id"] else "diagnostic"  # no complete counterpart
        del e["_rel"]
    doc = {
        "schema": "amd-ai-lab.trace-receipts.v1", "task": "AMD-AI-LAB-TRACE-RECEIPTS-1",
        "manifest": str(RETAINED_ROOT / "MANIFEST.json"),
        "manifest_total_files": len(manifest["files"]), "kernel_trace_count": len(entries),
        "mapped_commit_count": sum(1 for e in entries if e["commit_sha"]),
        "null_commit_count": sum(1 for e in entries if not e["commit_sha"]),
        "traces": entries, "complete_before_after_pairs": pairs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}: {len(entries)} traces, {doc['mapped_commit_count']} with commit, {len(pairs)} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
