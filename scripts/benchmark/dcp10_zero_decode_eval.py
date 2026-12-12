#!/usr/bin/env python3
"""DCP-10 zero-decode discover_candidates ranking evaluation on ContextBench.

Probes local availability of the ContextBench dataset (Lite Python 266 + C/C++ 128),
cached repo checkouts (CONTEXTBENCH_TMP_ROOT only, never /tmp) and the five arm tools,
runs every locally runnable zero-decode arm through the orchestrator's real
``discover_candidates -> cost_candidates -> pack_to_budget`` path and scores with
``dcp10_contextbench_scorer.score_contextbench_cohort`` (macro per task). Missing
dataset / repos / tools fail closed with exact counts; no score is ever fabricated.

Run with the orchestrator venv (read-only import of /mnt/raid0/llm/epyc-orchestrator):
  nice -n 19 taskset -c 92-95 /mnt/raid0/llm/epyc-orchestrator/.venv/bin/python \
      scripts/benchmark/dcp10_zero_decode_eval.py --out data/p2-cpu-probes/...json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ORCH_ROOT = Path(os.environ.get("EPYC_ORCH_ROOT", "/mnt/raid0/llm/epyc-orchestrator"))
CONTEXTBENCH_TMP_ROOT = Path(
    os.environ.get("CONTEXTBENCH_TMP_ROOT", "/mnt/raid0/llm/tmp/contextbench_work")
)
EXPECTED_COUNTS = {"lite_python": 266, "c_cpp": 128}
BUDGETS = (2000, 4000, 8000)
ARMS = {
    "a_task_root_lexical": "discover_candidates over task-root lexical code search",
    "b_colgrep": "ColGREP (LateOn-Code-edge) top-k",
    "c_colgrep_gitnexus_append": "ColGREP + 1-hop GitNexus edges conf>=0.9 appended",
    "d_colgrep_gitnexus_rerank": "ColGREP re-ranked by same GitNexus edges (rerank-only)",
    "e_ripwire_pack_task": "ripwire --for/--pack-task at pinned SHA",
}
DATASET_SEARCH_ROOTS = (
    CONTEXTBENCH_TMP_ROOT,
    Path("/mnt/raid0/llm/data"),
    Path("/mnt/raid0/llm/artifacts/ni38-contextbench-score-run-37345306976"),
    Path.home() / ".cache" / "huggingface",
)
COLGREP_BINS = (Path("/mnt/raid0/llm/UTILS/bin/colgrep-1.2.0"), Path("/mnt/raid0/llm/UTILS/bin/colgrep"))
RIPWIRE_BINS = (Path("/mnt/raid0/llm/UTILS/bin/ripwire"),)


def _import_scorer():
    if str(ORCH_ROOT) not in sys.path:
        sys.path.insert(0, str(ORCH_ROOT))
    from scripts.benchmark import dcp10_contextbench_scorer as scorer  # noqa: PLC0415

    return scorer


def _which(name: str, extra: Sequence[Path] = ()) -> str | None:
    for p in extra:
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return shutil.which(name)


def find_dataset_files(roots: Sequence[Path] = DATASET_SEARCH_ROOTS, max_depth: int = 6) -> list[str]:
    """Return ContextBench-named jsonl/json/parquet files under ``roots`` (bounded walk)."""
    found: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if len(Path(dirpath).parts) - base_depth >= max_depth:
                dirnames[:] = []
            for fn in filenames:
                low = (Path(dirpath).name + "/" + fn).lower()
                if "contextbench" in low.replace("-", "").replace("_", "") and fn.endswith(
                    (".jsonl", ".parquet", ".json")
                ):
                    found.append(str(Path(dirpath) / fn))
    return sorted(found)


def load_task_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else []
    return [r for r in rows if isinstance(r, dict) and "gold_context" in r]


def probe_arms() -> dict[str, Any]:
    colgrep = _which("colgrep", COLGREP_BINS)
    gitnexus = _which("gitnexus")
    ripwire = _which("ripwire", RIPWIRE_BINS)
    tools = {"rg": shutil.which("rg"), "colgrep": colgrep, "gitnexus": gitnexus, "ripwire": ripwire}
    return {
        "tools": tools,
        "arms": {
            "a_task_root_lexical": {"tool_present": True, "needs": ["orchestrator src (pure python)"]},
            "b_colgrep": {"tool_present": colgrep is not None, "needs": ["colgrep", "per-repo index"]},
            "c_colgrep_gitnexus_append": {
                "tool_present": colgrep is not None and gitnexus is not None,
                "needs": ["colgrep", "gitnexus per-repo analyze index"],
            },
            "d_colgrep_gitnexus_rerank": {
                "tool_present": colgrep is not None and gitnexus is not None,
                "needs": ["colgrep", "gitnexus per-repo analyze index"],
            },
            "e_ripwire_pack_task": {"tool_present": ripwire is not None, "needs": ["ripwire binary"]},
        },
    }


def resolve_checkout(row: Mapping[str, Any], root: Path = CONTEXTBENCH_TMP_ROOT) -> Path | None:
    """Locate a cached checkout for a task under CONTEXTBENCH_TMP_ROOT only (no cloning)."""
    tid = str(row.get("instance_id") or row.get("task_id"))
    for cand in (root / "checkouts" / tid, root / tid):
        if (cand / ".git").exists() or (cand.is_dir() and any(cand.iterdir())):
            return cand
    return None


def git_ls_files(repo: Path) -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files"], capture_output=True, text=True, check=True
    ).stdout
    return {ln for ln in out.splitlines() if ln}


def run_lexical_arm(
    tasks: Sequence[Mapping[str, Any]], checkout_roots: Mapping[str, Path], *, arm: str = "a_task_root_lexical"
) -> dict[str, Any]:
    """Run arm (a) end-to-end and score it with the DCP-10 scorer (macro per task)."""
    scorer = _import_scorer()
    preds, repo_files = [], {}
    for row in tasks:
        tid = str(row.get("instance_id") or row.get("task_id"))
        root = checkout_roots[tid]
        repo_files[tid] = git_ls_files(root)
        p = scorer.run_task_discovery_and_pack(row, repo_root=root, arm=arm, budgets=BUDGETS)
        preds.append({k: p[k] for k in ("task_id", "arm", "status", "pred_files", "pred_spans", "pack_candidates")})
    report = scorer.score_contextbench_cohort(
        tasks,
        preds,
        declared_arms=[arm],
        budgets=BUDGETS,
        repo_files_by_task=repo_files,
        checkout_roots_by_task=dict(checkout_roots),
    )
    return {"predictions": preds, "report": scorer._round_floats(report)}


def build_fixture_repo(root: Path) -> tuple[dict[str, Any], Path]:
    """Create a small real git checkout + ContextBench-shaped task row (deterministic)."""
    repo = root / "fixture_repo"
    (repo / "pkg").mkdir(parents=True)
    lines = ["import os", ""]
    for i in range(1, 40):
        lines += [f"def filler_{i}(x):", f"    return x + {i}", ""]
    lines += [
        "def resolve_widget_token(token_name):",
        "    cleaned = token_name.strip()",
        "    return cleaned.lower()",
        "",
    ]
    (repo / "pkg" / "widgets.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (repo / "pkg" / "unrelated.py").write_text("def nothing():\n    return 0\n", encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"}
    for cmd in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "add", "-A"],
        ["git", "-c", "user.name=fx", "-c", "user.email=fx@example.invalid", "commit", "-qm", "fixture"],
    ):
        subprocess.run(cmd, cwd=repo, check=True, env=env)
    start = lines.index("def resolve_widget_token(token_name):") + 1
    row = {
        "instance_id": "fixture__widgets-1",
        "repo": "fixture/widgets",
        "language": "python",
        "problem_statement": "resolve_widget_token returns wrong cleaned token_name",
        "gold_context": [{"file": "pkg/widgets.py", "start_line": start, "end_line": start + 2}],
    }
    return row, repo


def summarize(report: Mapping[str, Any]) -> dict[str, Any]:
    """Compact macro tables: {cohort: {arm: {scope_label: {metric: value}}}}."""
    out: dict[str, Any] = {}
    for cohort in ("full_cohort", "resolvable_only"):
        c = report.get(cohort) or {}
        arms_out: dict[str, Any] = {}
        for arm in c.get("arms") or []:
            arms_out[arm["arm"]] = {
                "denominator_count": arm.get("denominator_count"),
                **{
                    sc["budget_label"]: {k: v["value"] for k, v in sorted(sc["metrics_macro"].items())}
                    for sc in arm.get("scopes", [])
                },
            }
        out[cohort] = arms_out
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default=None, help="explicit ContextBench jsonl")
    args = ap.parse_args(argv)

    arms = probe_arms()
    dataset_files = [args.dataset] if args.dataset else find_dataset_files()
    tasks: list[dict[str, Any]] = []
    for f in dataset_files:
        try:
            tasks += load_task_rows(Path(f))
        except (OSError, ValueError):
            continue
    checkout_roots = {}
    for r in tasks:
        cp = resolve_checkout(r)
        if cp is not None:
            checkout_roots[str(r.get("instance_id") or r.get("task_id"))] = cp
    runnable_tasks = [r for r in tasks if str(r.get("instance_id") or r.get("task_id")) in checkout_roots]

    blockers: list[str] = []
    results: dict[str, Any] = {}
    if not tasks:
        status = "BLOCKED_DATASET_MISSING"
        blockers.append(
            "no ContextBench dataset (jsonl/json/parquet with gold_context) found under "
            + ", ".join(str(p) for p in DATASET_SEARCH_ROOTS)
        )
    elif not runnable_tasks:
        status = "BLOCKED_DATASET_MISSING"
        blockers.append(f"0/{len(tasks)} tasks have cached checkouts under {CONTEXTBENCH_TMP_ROOT}")
    else:
        res = run_lexical_arm(runnable_tasks, checkout_roots)
        results["a_task_root_lexical"] = summarize(res["report"])
        status = "PARTIAL_ARMS_BLOCKED"
    for name, info in arms["arms"].items():
        if name == "a_task_root_lexical":
            continue
        why = "tool missing" if not info["tool_present"] else "per-repo index requires dataset checkouts (none)"
        blockers.append(f"{name}: NOT RUN ({why})")

    # Pipeline self-check on a real local git fixture (NOT a ContextBench score).
    work = CONTEXTBENCH_TMP_ROOT / "dcp10_zero_decode_selfcheck"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        row, repo = build_fixture_repo(work)
        fx = run_lexical_arm([row], {row["instance_id"]: repo})
        selfcheck = {"label": "pipeline_selfcheck_fixture_not_contextbench", **summarize(fx["report"])}
    finally:
        shutil.rmtree(work, ignore_errors=True)

    receipt = {
        "schema": "epyc.dcp10.zero_decode_eval.v1",
        "task_id": "DCP-10",
        "date": "2026-12-12",
        "zero_inference": True,
        "gpu_used": False,
        "status": status,
        "expected_cohort": EXPECTED_COUNTS,
        "dataset_files_found": dataset_files,
        "tasks_loaded": len(tasks),
        "tasks_with_cached_checkout": len(runnable_tasks),
        "contextbench_tmp_root": str(CONTEXTBENCH_TMP_ROOT),
        "arm_descriptions": ARMS,
        "arm_availability": arms,
        "arms_run": sorted(results),
        "contextbench_macro_results": results or None,
        "blockers": blockers,
        "pipeline_selfcheck": selfcheck,
        "scorer": str(ORCH_ROOT / "scripts/benchmark/dcp10_contextbench_scorer.py"),
        "scorer_sha256": hashlib.sha256(
            (ORCH_ROOT / "scripts/benchmark/dcp10_contextbench_scorer.py").read_bytes()
        ).hexdigest(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "tasks_loaded": len(tasks), "blockers": len(blockers)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
