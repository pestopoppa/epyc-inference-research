#!/usr/bin/env python3
"""T4-v1.3 candidate distillation (offline, CPU-only, deterministic).

Emits a standalone candidate manifest + redaction receipt for three new
real-trace archetypes. The frozen v1.2 manifest is only READ (hash-verified),
never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "t4-live-work"
V12 = DATA / "t4_live_work_v1.2.manifest.json"
V12_SHA256 = "e46e6e75359f57ec5081ce40a1a165f1e6ad6688d908a902932423d7f3725ceb"
OUT_MANIFEST = DATA / "t4_live_work_v1.3_candidate.manifest.json"
OUT_RECEIPT = DATA / "t4_live_work_v1.3_redaction_receipt.json"
SCHEMA = "t4.live_work.v1.3.candidate"
HELD_OUT_FRACTION = 0.25
MIN_PER_ARCHETYPE = 8

# (topic, prompt, gold_rubric) -- abstracted from public task IDs/receipts in
# EPYC progress logs (2027-01-01/02). No paths, hosts, tokens or operator data.
SEEDS: dict[str, list[tuple[str, str, list[str]]]] = {
    "research_intake_synthesis": [
        ("license-gate-unlicensed-repo",
         "An intake candidate repo ships no license file. Decide whether its method may be adopted and how.",
         ["treat as all-rights-reserved", "clean-room reimplementation from the paper", "record decision in the license ledger"]),
        ("license-gate-noncommercial",
         "A candidate repo is under a non-commercial license (MITNC-style). Can code be vendored into the inference stack?",
         ["no vendoring", "clean-room only", "cite paper not code"]),
        ("roofline-decode-bandwidth",
         "A paper claims 2x decode speedup from a new attention kernel. On a single-socket 12-channel DDR5 CPU host, how do you sanity-check it?",
         ["decode is memory-bandwidth bound", "compute bytes/token vs channel bandwidth", "reject claims above roofline"]),
        ("gpu-arch-gating",
         "A GPU kernel idea needs tensor-core instructions absent on the gfx90a accelerator. Triage it.",
         ["check ISA availability", "offline ISA/VGPR/spill audit first", "defer if instruction missing"]),
        ("kb-duplicate-detection",
         "A new intake entry looks like an earlier KB entry under a different name. What is the correct handling?",
         ["search KB by method not name", "log as duplicate with reference", "do not file a second task"]),
        ("literature-expansion-saturation",
         "Wave 0 expansions produced more unseen citations. When does the expansion loop stop?",
         ["stop when zero unseen expansions remain", "cap waves", "record per-wave counts"]),
        ("claim-entailment-check",
         "A worker report states a speedup not in the cited abstract. What gate applies before archiving?",
         ["entailment check of claims vs sources", "zero not_entailed groups required", "quarantine otherwise"]),
        ("actionable-grounding",
         "Convert a survey finding into a filed task. What makes the actionable grounded rather than speculative?",
         ["names a concrete harness and acceptance test", "states hardware constraint", "states CU/compute cost up front"]),
        ("colab-vs-local-lane",
         "A proposal needs 30 GPU-hours of training. Which lane, and what must be true before filing?",
         ["GPU pilot goes to the Colab lane", "budget within CU allowance", "CPU-only prework filed at zero cost"]),
        ("steering-dedup",
         "A steering note resolves a previously open question. How do you avoid duplicating Colab or accelerator tasks?",
         ["check the mutation log first", "link to resolving receipt", "file nothing if already resolved"]),
    ],
    "fanout_dispatch_hygiene": [
        ("disjoint-write-sets",
         "Three parallel workers are proposed. Under what condition is the fan-out safe?",
         ["write sets are disjoint", "separate worktrees", "no shared mutable manifest"]),
        ("ceremony-antipattern",
         "A worker prompt demands reading five governance docs and running full gates before a one-line fix. Assess.",
         ["ceremony without ROI", "go straight to code and tests", "use grep for caller checks"]),
        ("cpu-pinning",
         "Two workers run tests concurrently on a shared host. What prevents interference with a live benchmark?",
         ["pin to a reserved core range", "nice lowest priority", "never touch benchmark cores"]),
        ("backlog-churn",
         "The backlog grew by 26 tasks but 9 are near-duplicates. How should dispatch proceed?",
         ["collapse duplicates", "dispatch by ROI not count", "gate dependent tasks on prerequisites"]),
        ("dependency-gating",
         "Task B depends on task A's receipt. May both be dispatched in the same wave?",
         ["no, gate B on A", "dispatch A first", "record dependency in the brief"]),
        ("git-safety-in-workers",
         "A worker is tempted to stash and commit to tidy its tree. What rule applies?",
         ["no stash/commit/push from workers", "leave changes in worktree", "orchestrator integrates"]),
        ("reply-budget",
         "A fan-out worker returns a 200-line report. What should the dispatch contract specify?",
         ["bounded reply length", "structured receipt over prose", "artifacts on disk not in chat"]),
        ("frozen-artifact-protection",
         "A worker's task touches a frozen v-prior manifest. What guard is required?",
         ["hash before and after", "read-only", "abort on mismatch"]),
        ("isolation-by-worktree",
         "Why dispatch each fan-out worker into its own worktree?",
         ["prevents cross-worker clobbering", "enables clean diff review", "cheap to discard"]),
        ("fanout-roi",
         "When is fan-out NOT worth it?",
         ["work is serial or tiny", "overlapping files", "coordination cost exceeds speedup"]),
    ],
    "production_cutover_forensics": [
        ("multi-server-parity",
         "After cutover, two of three model servers answer but one returns different tokens for a fixed prompt. First step?",
         ["compare build hash and flags across servers", "replay fixed prompt at temperature 0", "isolate the drifting server"]),
        ("shape-guard",
         "A new quantized model loads but outputs garbage. Which guard should have caught it?",
         ["tensor shape/dtype check at load", "fail closed", "compare against reference metadata"]),
        ("drift-guard",
         "Acceptance rate dropped after a config change though outputs look fine. What does the drift guard compare?",
         ["live metric vs baseline receipt", "alert on threshold", "roll back on breach"]),
        ("zero-downtime-swap",
         "How do you switch a live stack to a new build with no downtime?",
         ["start new instance on alternate port", "health and parity check", "atomic route flip with rollback ready"]),
        ("rollback-readiness",
         "What must exist before a production cutover begins?",
         ["known-good previous build retained", "tested rollback command", "recorded baseline receipt"]),
        ("log-forensics-ordering",
         "Server logs show errors at several times. How to find the causal event?",
         ["order by timestamp across servers", "find first deviation", "correlate with deploy events"]),
        ("fail-closed-rejection",
         "A grammar or reasoning-effort request is invalid. Where must rejection happen?",
         ["before circuit breaker and fallback", "return explicit 4xx", "never silently fall back"]),
        ("tool-leak-salvage",
         "A model emits tool-call XML inside its think block. What is safe handling?",
         ["typed salvage default-off", "bounded retry", "log leak for offline replay"]),
        ("stack-verification",
         "How do you verify the live stack post-cutover without disturbing traffic?",
         ["read-only health endpoints", "canary prompts with fixed seeds", "compare to pre-cutover receipts"]),
        ("receipt-provenance",
         "A cutover report claims success. What evidence makes it auditable?",
         ["SHA-256 of artifacts", "commit hashes of both builds", "pass/fail counts from tests"]),
    ],
}

DIFFICULTY = {"research_intake_synthesis": "architect",
              "fanout_dispatch_hygiene": "frontdoor",
              "production_cutover_forensics": "coder"}

# Redaction verifier patterns (name -> regex). Synthetic secrets are built at
# test time so this file never contains a real-looking credential.
LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    "home_dir": re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"),
    "raid_path": re.compile(r"/mnt/raid\d+/[^\s\"']*"),
    "workspace_path": re.compile(r"/workspace/[^\s\"']*"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "bearer": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "kv_secret": re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\s*[=:]\s*['\"]?[A-Za-z0-9._/+-]{8,}"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def scan_text(text: str) -> dict[str, int]:
    """Return {pattern_name: hit_count} for every pattern with >=1 hit."""
    hits = {}
    for name, pat in LEAK_PATTERNS.items():
        n = len(pat.findall(text))
        if n:
            hits[name] = n
    return hits


def _split_labels(ids: list[str]) -> dict[str, str]:
    """Deterministic split: rank by sha256(id); top quartile (>=2) is held_out."""
    ranked = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    n_held = max(2, round(len(ids) * HELD_OUT_FRACTION))
    held = set(ranked[:n_held])
    return {i: ("held_out" if i in held else "dev") for i in ids}


def build_questions() -> list[dict]:
    rows: list[dict] = []
    for arch, seeds in SEEDS.items():
        ids = []
        for topic, _, _ in seeds:
            h = hashlib.sha256(f"t4v13|{arch}|{topic}".encode()).hexdigest()[:8]
            ids.append(f"t4v13_{arch}_{h}")
        split = _split_labels(ids)
        for qid, (topic, prompt, rubric) in zip(ids, seeds):
            rows.append({
                "task_id": qid,
                "archetype": arch,
                "topic": topic,
                "difficulty": DIFFICULTY[arch],
                "source_kind": "redacted_progress_trace",
                "split": split[qid],
                "prompt": prompt,
                "gold_rubric": rubric,
            })
    return rows


def build(v12_path: Path = V12) -> tuple[dict, dict]:
    raw = v12_path.read_bytes()
    before = sha256_bytes(raw)
    if before != V12_SHA256:
        raise SystemExit(f"v1.2 manifest hash mismatch: {before}")
    v12_ids = set(json.loads(raw)["task_ids"])
    rows = build_questions()
    overlap = sorted(v12_ids & {r["task_id"] for r in rows})
    if overlap:
        raise SystemExit(f"v1.2 id overlap: {overlap[:3]}")
    by_arch: dict[str, int] = {}
    by_split: dict[str, int] = {}
    for r in rows:
        by_arch[r["archetype"]] = by_arch.get(r["archetype"], 0) + 1
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    if min(by_arch.values()) < MIN_PER_ARCHETYPE:
        raise SystemExit("archetype below minimum count")
    manifest = {
        "schema": SCHEMA,
        "status": "candidate",
        "frozen_parent": {"path": "t4_live_work_v1.2.manifest.json", "sha256": V12_SHA256,
                          "n_tasks": len(v12_ids)},
        "n_tasks": len(rows),
        "by_archetype": dict(sorted(by_arch.items())),
        "by_split": dict(sorted(by_split.items())),
        "held_out_fraction": HELD_OUT_FRACTION,
        "task_ids": [r["task_id"] for r in rows],
        "tasks": rows,
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    leaks = scan_text(text)
    after = sha256_bytes(v12_path.read_bytes())
    receipt = {
        "schema": "t4.live_work.v1.3.redaction_receipt",
        "candidate_manifest_sha256": sha256_bytes(text.encode()),
        "v12_sha256_before": before,
        "v12_sha256_after": after,
        "v12_unchanged": before == after == V12_SHA256,
        "v12_id_overlap": len(overlap),
        "patterns_checked": sorted(LEAK_PATTERNS),
        "leak_count": sum(leaks.values()),
        "leaks_by_pattern": leaks,
        "n_tasks": len(rows),
        "by_archetype": manifest["by_archetype"],
        "by_split": manifest["by_split"],
    }
    if leaks or not receipt["v12_unchanged"]:
        raise SystemExit(f"redaction/immutability failure: {leaks}")
    return manifest, receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-out", type=Path, default=OUT_MANIFEST)
    ap.add_argument("--receipt-out", type=Path, default=OUT_RECEIPT)
    args = ap.parse_args(argv)
    manifest, receipt = build()
    args.manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    receipt["candidate_manifest_sha256"] = sha256_bytes(args.manifest_out.read_bytes())
    args.receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"wrote {manifest['n_tasks']} tasks; leaks={receipt['leak_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
