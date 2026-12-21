#!/usr/bin/env python3
"""Build, 3/3 gold-verify, cap, and seal the T4 Live-Work evaluation battery."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.benchmark.t4_live_work.harvesters import (
    harvest_codebase_audit,
    harvest_diff_review,
    harvest_dispatch_scoping,
    harvest_log_forensics,
    harvest_pinned_bugfix,
    harvest_tool_compaction,
)
from scripts.benchmark.t4_live_work.git_harvesters import hidden_audit_symbols
from scripts.benchmark.t4_live_work.oracles import validate_gold_3x
from scripts.benchmark.t4_live_work.schema import (
    ARCHETYPES,
    CUTOFF_DATE,
    compute_manifest,
    validate_task,
)

DEFAULT_GIT_REPOS = (
    "/mnt/raid0/llm/epyc-orchestrator",
    "/mnt/raid0/llm/epyc-inference-research",
)


def _content_fingerprint(task: dict) -> str:
    payload = json.dumps(
        {
            "archetype": task.get("archetype"),
            "prompt": task.get("prompt"),
            "oracle": task.get("oracle"),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _harvest_for_archetype(
    archetype: str, *, repos: tuple[str, ...], cutoff: str, candidate_limit: int
) -> list[dict]:
    if archetype == "pinned_bugfix":
        return harvest_pinned_bugfix(repos, cutoff=cutoff, limit=candidate_limit)
    if archetype == "diff_review":
        return harvest_diff_review(repos, cutoff=cutoff, limit=candidate_limit)
    if archetype == "codebase_audit":
        return harvest_codebase_audit(repos, cutoff=cutoff, limit=candidate_limit)
    if archetype == "log_forensics":
        return harvest_log_forensics(None, cutoff=cutoff, limit=candidate_limit)
    if archetype == "dispatch_scoping":
        return harvest_dispatch_scoping(None, cutoff=cutoff, limit=candidate_limit)
    if archetype == "tool_compaction":
        return harvest_tool_compaction(None, cutoff=cutoff, limit=candidate_limit)
    raise ValueError(f"unknown archetype: {archetype}")


def build_battery(
    *,
    archetypes: tuple[str, ...] = ARCHETYPES,
    cap_per_archetype: int = 30,
    validate_gold_runs: int = 3,
    cutoff: str = CUTOFF_DATE,
    repos: tuple[str, ...] = DEFAULT_GIT_REPOS,
    out_jsonl: Path,
    out_manifest: Path,
    dry_run: bool = False,
) -> dict:
    selected: list[dict] = []
    seen_ids: set[str] = set()
    seen_fps: set[str] = set()
    stats: dict[str, dict[str, int]] = {}

    for arch in archetypes:
        # Over-harvest 4x for pinned_bugfix (some parent commits may already pass/skip) and 2x elsewhere.
        cand_limit = cap_per_archetype * (4 if arch == "pinned_bugfix" else 2)
        candidates = _harvest_for_archetype(arch, repos=repos, cutoff=cutoff, candidate_limit=cand_limit)
        print(f"[t4-build] {arch:18s}: harvested {len(candidates)} candidates, validating...", flush=True)
        kept: list[dict] = []
        rejected_schema = 0
        rejected_dup = 0
        rejected_gold = 0

        # Pre-filter schema + dedup before running gold validation.
        pre_valid: list[tuple[dict, str, str]] = []
        for task in candidates:
            if arch == "codebase_audit" and hidden_audit_symbols(task):
                rejected_schema += 1
                continue
            if validate_task(task):
                rejected_schema += 1
                continue
            tid = task["task_id"]
            fp = _content_fingerprint(task)
            if tid in seen_ids or fp in seen_fps:
                rejected_dup += 1
                continue
            seen_ids.add(tid)
            seen_fps.add(fp)
            pre_valid.append((task, tid, fp))

        if validate_gold_runs > 0 and arch == "pinned_bugfix" and pre_valid:
            # Validate in small concurrent batches of 4 on spare cores, stopping once cap is filled.
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start in range(0, len(pre_valid), 8):
                    if len(kept) >= cap_per_archetype:
                        break
                    batch = pre_valid[start:start + 8]
                    futs = [pool.submit(validate_gold_3x, t, runs=validate_gold_runs) for t, _, _ in batch]
                    for (t, _, _), fut in zip(batch, futs, strict=True):
                        if len(kept) >= cap_per_archetype:
                            break
                        if fut.result()["valid"]:
                            kept.append(t)
                        else:
                            rejected_gold += 1
                    print(
                        f"  [pinned_bugfix] checked {min(start + 8, len(pre_valid))}/{len(pre_valid)} "
                        f"-> admitted {len(kept)}/{cap_per_archetype} (rej_gold={rejected_gold})",
                        flush=True,
                    )
        else:
            for task, _, _ in pre_valid:
                if len(kept) >= cap_per_archetype:
                    break
                if validate_gold_runs > 0:
                    gold_res = validate_gold_3x(task, runs=validate_gold_runs)
                    if not gold_res["valid"]:
                        rejected_gold += 1
                        continue
                kept.append(task)

        selected.extend(kept)
        stats[arch] = {
            "candidates": len(candidates),
            "admitted": len(kept),
            "rejected_schema": rejected_schema,
            "rejected_dup": rejected_dup,
            "rejected_gold": rejected_gold,
        }
        print(
            f"[t4-build] {arch:18s}: admitted={len(kept):2d}/{cap_per_archetype} "
            f"(cands={len(candidates)}, rej_gold={rejected_gold}, rej_dup={rejected_dup}, rej_schema={rejected_schema})",
            flush=True,
        )

    if dry_run:
        return {"dry_run": True, "n_tasks": len(selected), "stats": stats}

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for t in selected:
            fh.write(json.dumps(t, sort_keys=True) + "\n")

    manifest = compute_manifest(selected, out_jsonl)
    manifest["cap_per_archetype"] = cap_per_archetype
    manifest["validate_gold_runs"] = validate_gold_runs
    manifest["local_jsonl_path"] = str(out_jsonl)
    manifest["local_jsonl_bytes"] = out_jsonl.stat().st_size
    manifest["build_stats"] = stats

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cap-per-archetype", type=int, default=30)
    ap.add_argument("--out-jsonl", type=Path, default=Path("/mnt/raid0/llm/data/eval/t4_live_work_v1/t4_v1.jsonl"))
    ap.add_argument("--out-manifest", type=Path, default=Path("data/t4-live-work/t4_live_work_v1.manifest.json"))
    ap.add_argument("--validate-gold-runs", type=int, default=3)
    ap.add_argument("--cutoff", default=CUTOFF_DATE)
    ap.add_argument("--archetypes", default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.archetypes == "all":
        archs = ARCHETYPES
    else:
        archs = tuple(x.strip() for x in args.archetypes.split(",") if x.strip())
        bad = [a for a in archs if a not in ARCHETYPES]
        if bad:
            ap.error(f"unknown archetypes: {bad}")

    manifest = build_battery(
        archetypes=archs,
        cap_per_archetype=args.cap_per_archetype,
        validate_gold_runs=args.validate_gold_runs,
        cutoff=args.cutoff,
        out_jsonl=args.out_jsonl,
        out_manifest=args.out_manifest,
        dry_run=args.dry_run,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "task_ids"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
