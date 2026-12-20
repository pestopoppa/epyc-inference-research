#!/usr/bin/env python3
"""Offline trajectory extractor for DM-PER-TRANSITION-LORA-1 (stdlib only)."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

EDGES = ("ingress", "post_frontdoor", "phase_a", "post_specialist")
NON_SPECIALIST = {"frontdoor", "architect_general", "architect_critic"}
ROLE_TO_TIER = {
    "frontdoor": "simple_worker",
    "coder_escalation": "hard_code_math",
    "architect_general": "architect_consult",
}


def split_for(task_id: str, seed: int) -> str:
    h = int(hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        hits = sorted(glob.glob(p))
        out.extend(Path(h) for h in (hits or [p]) if Path(h).is_file())
    return sorted(set(out))


def read_events(files: list[Path], min_ts: str | None = None):
    for f in files:
        with f.open(errors="replace") as fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if min_ts and str(ev.get("timestamp", "")) < min_ts:
                    continue
                if isinstance(ev, dict) and ev.get("task_id"):
                    yield ev


def _succeeded(ev: dict, d: dict) -> bool:
    if d.get("success") is False or d.get("error"):
        return False
    return ev.get("outcome") not in ("failure", "failed", "error")


def thinking_tier(gate: dict, d: dict) -> str:
    cands = [gate.get("thinking_tier")] + [
        c.get("thinking_tier") for c in reversed(gate.get("catalogues") or []) if isinstance(c, dict)
    ]
    for c in cands:
        if c in ("none", "concise", "deep"):
            return c
    toks = d.get("tokens_generated") or 0
    if d.get("final_answer_role") in ("architect_general", "coder_escalation") and toks > 1500:
        return "deep"
    return "none" if toks < 300 else "concise" if toks < 2000 else "deep"


def build(events, seed: int) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for ev in events:
        t = tasks.setdefault(ev["task_id"], {"esc": False})
        et = ev.get("event_type")
        if et == "routing_decision":
            t.setdefault("route", ev)
        elif et == "task_completed":
            t["done"] = ev
        elif et == "escalation_triggered":
            t["esc"] = True
    return tasks


def _rd(route) -> dict:
    return (route or {}).get("data") or {}


def _ctx(route, _unused=False) -> dict:
    rd = _rd(route)
    return {k: rd.get(k) for k in ("difficulty_band", "factual_risk_band", "active_requests")}


def _prompt_chars(rd: dict):
    w = rd.get("work") or {}
    p = w.get("prompt") if isinstance(w, dict) else None
    if p is None:
        tr = rd.get("task_record_v1") or {}
        p = tr.get("prompt") if isinstance(tr, dict) else None
    return len(p) if isinstance(p, str) else None


def records(tasks: dict[str, dict], seed: int) -> list[dict]:
    rows: dict[tuple, dict] = {}

    def add(edge, tid, feats, labels):
        rows.setdefault((edge, tid), {"edge": edge, "task_id": tid,
                                      "split": split_for(tid, seed), "features": feats, "labels": labels, "metadata": metadata})

    for tid, t in sorted(tasks.items()):
        done, route = t.get("done"), t.get("route")
        dd = (done or {}).get("data") or {}
        rd = _rd(route)
        group_key = rd.get("prompt_hash") or rd.get("question_id") or dd.get("prompt_hash") or dd.get("question_id") or tid
        metadata = {"group_key": group_key, "passing": _succeeded(done, dd) if done else False,
                    "reward": dd.get("reward", 0), "token_cost": dd.get("tokens_generated")}
        frozen = rd.get("frozen_tool_outputs", dd.get("frozen_tool_outputs"))
        if frozen is not None:
            canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            metadata["frozen_tool_outputs_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
            metadata["frozen_tool_outputs_preview"] = canonical[:256]
        ok = _succeeded(done, dd) if done else True
        lineage = list(dd.get("delegation_lineage") or [])
        final = dd.get("final_answer_role")
        if route and done:
            rd = route.get("data") or {}
            gate = rd.get("decision_model_gate") or {}
            cats = gate.get("catalogues") or []
            tier = cats[-1].get("route_tier") if cats and isinstance(cats[-1], dict) else None
            if not tier and ok:
                tier = ROLE_TO_TIER.get(final)
            if tier:
                feats = {k: rd.get(k) for k in ("difficulty_band", "difficulty_score", "factual_risk_band",
                                                "factual_risk_score", "active_requests", "memrl_top_role",
                                                "memrl_priors_supplied", "workload_class", "request_priority")}
                feats["prompt_chars"] = _prompt_chars(rd)
                add("ingress", tid, feats, {"route_tier": tier, "thinking_tier": thinking_tier(gate, dd)})
        if not done:
            continue
        specialists = [r for r in lineage if r not in NON_SPECIALIST]
        gate_u = dd.get("uncertainty_gate")
        if (lineage[:1] == ["frontdoor"] or (not lineage and dd.get("producer_role") == "frontdoor")
                or gate_u):
            acc = ok and not t["esc"] and final in (None, "frontdoor") and not specialists \
                and (gate_u or {}).get("action", "accept") == "accept"
            su = (gate_u or {}).get("summary") or {}
            add("post_frontdoor", tid, {"uncertainty_score": su.get("uncertainty_score"),
                                        "mean_logprob": su.get("mean_logprob"), "min_logprob": su.get("min_logprob"),
                                        "answer_chars": dd.get("answer_chars"),
                                        "tokens_generated": dd.get("tokens_generated"), **_ctx(route)},
                {"decision": "accept" if acc else "escalate"})
        if "architect_general" in lineage or dd.get("producer_role") == "architect_general":
            add("phase_a", tid, {**_ctx(route, True), "difficulty_score": _rd(route).get("difficulty_score"),
                                 "factual_risk_score": _rd(route).get("factual_risk_score"),
                                 "memrl_top_role": _rd(route).get("memrl_top_role"),
                                 "prompt_chars": _prompt_chars(_rd(route))},
                {"decision": "delegate" if specialists else "direct"})
        if specialists:
            first = next(i for i, r in enumerate(lineage) if r not in NON_SPECIALIST)
            redo = (not ok or len(specialists) >= 2 or "architect_general" in lineage[first + 1:])
            add("post_specialist", tid, {"specialist": specialists[0], **_ctx(route),
                                         "answer_chars": dd.get("answer_chars"),
                                         "prompt_eval_ms": dd.get("prompt_eval_ms"),
                                         "generation_ms": dd.get("generation_ms")},
                {"decision": "reinvestigate" if redo else "finalize"})
    return list(rows.values())


def select_best_of_n_teachers(recs: list[dict]) -> list[dict]:
    groups = {}
    for row in recs:
        meta = row.get("metadata", {})
        if meta.get("passing", False):
            groups.setdefault((row["edge"], meta.get("group_key", row["task_id"])), []).append(row)
    def rank(row):
        meta = row.get("metadata", {})
        reward, cost = meta.get("reward"), meta.get("token_cost")
        return (-(reward if isinstance(reward, (int, float)) else 0),
                cost if isinstance(cost, (int, float)) else float("inf"), str(row["task_id"]))
    return [min(group, key=rank) for _, group in sorted(groups.items())]


def summarize(recs: list[dict], min_rows: int) -> dict:
    counts = {e: 0 for e in EDGES}
    labels: dict[str, Counter] = {e: Counter() for e in EDGES}
    splits: dict[str, Counter] = {e: Counter() for e in EDGES}
    for r in recs:
        counts[r["edge"]] += 1
        splits[r["edge"]][r["split"]] += 1
        labels[r["edge"]][json.dumps(r["labels"], sort_keys=True)] += 1
    return {"edge_counts": counts, "multitask_count": len(recs),
            "split_counts": {e: dict(splits[e]) for e in EDGES},
            "label_distributions": {e: dict(labels[e]) for e in EDGES},
            "min_rows_per_edge": min_rows,
            "ready_for_colab": all(counts[e] >= min_rows for e in EDGES)}


def write_all(recs: list[dict], out: Path, summary: dict) -> dict:
    sums: dict[str, str] = {}
    groups: dict[tuple, list] = {}
    for r in recs:
        groups.setdefault((r["edge"], r["split"]), []).append(r)
        groups.setdefault(("multitask", r["split"]), []).append(r)
    for edge in (*EDGES, "multitask"):
        for sp in ("train", "val", "test"):
            p = out / edge / f"{sp}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            body = "".join(json.dumps(r, sort_keys=True) + "\n"
                           for r in sorted(groups.get((edge, sp), []), key=lambda r: (r["edge"], r["task_id"])))
            p.write_text(body)
            sums[str(p.relative_to(out))] = hashlib.sha256(body.encode()).hexdigest()
    summary["sha256"] = sums
    (out / "readiness_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--progress-jsonl", nargs="+", required=True)
    ap.add_argument("--journal-jsonl")
    ap.add_argument("--out-dir")
    ap.add_argument("--min-rows-per-edge", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-timestamp", default=None)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--best-of-n", action="store_true")
    a = ap.parse_args(argv)
    if not a.audit_only and not a.out_dir:
        ap.error("--out-dir required unless --audit-only")
    files = expand(a.progress_jsonl)
    recs = records(build(read_events(files, a.min_timestamp), a.seed), a.seed)
    if a.best_of_n:
        recs = select_best_of_n_teachers(recs)
        for rec in recs:
            rec["split"] = split_for(str(rec["metadata"]["group_key"]), a.seed)
    summary = summarize(recs, a.min_rows_per_edge)
    summary["progress_files"] = [str(f) for f in files]
    if a.journal_jsonl and Path(a.journal_jsonl).is_file():
        with open(a.journal_jsonl, errors="replace") as fh:
            summary["journal_rows"] = sum(1 for ln in fh if ln.strip())
    if not a.audit_only:
        summary = write_all(recs, Path(a.out_dir), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
