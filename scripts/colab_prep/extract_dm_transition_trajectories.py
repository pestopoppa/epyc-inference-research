#!/usr/bin/env python3
"""Offline trajectory extractor for DM-PER-TRANSITION-LORA-1 (stdlib only)."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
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


def _prompt_chars(rd: dict, dd: dict | None = None):
    for src in (rd, dd or {}):
        tr = src.get("task_record_v1")
        if isinstance(tr, dict) and isinstance(tr.get("prompt_chars"), int):
            return tr["prompt_chars"]
    w = rd.get("work") or {}
    p = w.get("prompt") if isinstance(w, dict) else None
    if p is None:
        tr = rd.get("task_record_v1") or {}
        p = tr.get("prompt") if isinstance(tr, dict) else None
    return len(p) if isinstance(p, str) else None


def normalize_answer_text(s) -> str:
    return re.sub(r"\s+", " ", str(s).casefold().strip())


def normalized_answer_hash(s):
    if s is None:
        return None
    norm = normalize_answer_text(s)
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def window(s, n: int):
    """Bounded head+tail window (len <= n)."""
    if not isinstance(s, str):
        return None
    if len(s) <= n:
        return s
    h = (n - 3) // 2
    return s[:h] + "..." + s[len(s) - h:]


def load_journal(path):
    """answer_hash -> list of question_result summaries; plus holdout helper rows."""
    idx: dict[str, list] = {}
    allq: list[dict] = []
    n = 0
    with open(path, errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            n += 1
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            ed = row.get("eval_details") if isinstance(row, dict) else None
            for qr in (ed or {}).get("question_results") or []:
                if not isinstance(qr, dict):
                    continue
                h = qr.get("answer_hash") or normalized_answer_hash(qr.get("answer") or qr.get("final_answer"))
                tier = qr.get("tier", ed.get("tier", row.get("tier")))
                try:
                    tier = int(tier) if tier is not None else None
                except (TypeError, ValueError):
                    tier = None
                ent = {"trial_id": qr.get("trial_id", row.get("trial_id")), "tier": tier,
                       "correct": qr.get("correct"), "route": qr.get("route"),
                       "tokens_generated": qr.get("tokens_generated"),
                       "question_id": qr.get("question_id")}
                allq.append(ent)
                if h:
                    idx.setdefault(h, []).append(ent)
    return {"index": idx, "all": allq, "rows": n}


def match_journal(index: dict, answer, tokens, final):
    h = normalized_answer_hash(answer)
    cands = index.get(h) if h else None
    if not cands:
        return None
    for pred in (lambda c: c.get("tokens_generated") == tokens and c.get("route") == final,
                 lambda c: c.get("tokens_generated") == tokens,
                 lambda c: c.get("route") == final):
        hit = [c for c in cands if pred(c)]
        if hit:
            return hit[0]
    return cands[0]


def load_prompt_pool(path, qids: set) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path or not qids:
        return out
    with open(path, errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            q = row.get("question_id", row.get("id"))
            if q is None or str(q) not in qids or str(q) in out:
                continue
            out[str(q)] = {"request": window(row.get("prompt"), 800), "context": window(row.get("context"), 200)}
    return out


def _tier_rank(t):
    return {"simple_worker": 0, "hard_code_math": 1, "architect_consult": 2}.get(t, 3)


def records(tasks: dict[str, dict], seed: int, journal: dict | None = None, prompt_pool_path=None,
            holdout_tiers=(), stats: dict | None = None) -> list[dict]:
    rows: dict[tuple, dict] = {}
    index = (journal or {}).get("index") or {}
    holdout_tiers = {int(t) for t in holdout_tiers}

    # pass 1: per-task info
    info: dict[str, dict] = {}
    for tid, t in sorted(tasks.items()):
        done, route = t.get("done"), t.get("route")
        dd = (done or {}).get("data") or {}
        rd = _rd(route)
        match = None
        if done and index:
            w = dd.get("work") or {}
            match = match_journal(index, w.get("answer") if isinstance(w, dict) else None,
                                  dd.get("tokens_generated"), dd.get("final_answer_role"))
        tr = dd.get("task_record_v1")
        pref = tr.get("prompt_ref") if isinstance(tr, dict) else None
        mq = match.get("question_id") if match else None
        gk = (pref or mq or rd.get("prompt_hash") or rd.get("question_id") or dd.get("prompt_hash")
              or dd.get("question_id") or tid)
        corr = match.get("correct") if match else None
        lineage = list(dd.get("delegation_lineage") or [])
        info[tid] = {"gk": str(gk), "match": match, "qid": mq, "correct": corr if isinstance(corr, bool) else None,
                     "tier": match.get("tier") if match else None,
                     "other_qids": {str(x) for x in (rd.get("question_id"), dd.get("question_id")) if x},
                     "specialists": [r for r in lineage if r not in NON_SPECIALIST]}
    # holdout isolation
    hq: set = {str(c["question_id"]) for c in (journal or {}).get("all", [])
               if holdout_tiers and c.get("tier") in holdout_tiers and c.get("question_id") is not None}
    hg: set = set()
    if holdout_tiers:
        for i in info.values():
            if i["tier"] in holdout_tiers:
                hg.add(i["gk"])
                if i["qid"]:
                    hq.add(str(i["qid"]))
        for i in info.values():
            if i["gk"] in hq or (i["qid"] and str(i["qid"]) in hq) or (i["other_qids"] & hq):
                hg.add(i["gk"])
    # group-level delegate success
    deleg_ok = {i["gk"] for i in info.values() if i["correct"] is True and i["specialists"]}
    pool = load_prompt_pool(prompt_pool_path, {q for i in info.values() for q in
                                               ([str(i["qid"])] if i["qid"] else []) + list(i["other_qids"])}) \
        if prompt_pool_path else {}
    pool_hits = 0

    for tid, t in sorted(tasks.items()):
        done, route = t.get("done"), t.get("route")
        dd = (done or {}).get("data") or {}
        rd = _rd(route)
        inf = info[tid]
        group_key, correct, specialists = inf["gk"], inf["correct"], inf["specialists"]
        is_hold = group_key in hg or (inf["qid"] and str(inf["qid"]) in hq) or bool(inf["other_qids"] & hq)
        split = "test" if is_hold else split_for(group_key, seed)
        metadata = {"group_key": group_key, "passing": _succeeded(done, dd) if done else False,
                    "reward": dd.get("reward", 0), "token_cost": dd.get("tokens_generated"),
                    "journal_matched": inf["match"] is not None, "correct": correct,
                    "question_id": inf["qid"], "tier": inf["tier"]}
        extra: dict = {}
        pq = next((q for q in ([str(inf["qid"])] if inf["qid"] else []) + sorted(inf["other_qids"]) if q in pool), None)
        if pq:
            pool_hits += 1
            extra = {"request": pool[pq]["request"], "context": pool[pq]["context"]}
        frozen = rd.get("frozen_tool_outputs", dd.get("frozen_tool_outputs"))
        if frozen is not None:
            canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            metadata["frozen_tool_outputs_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
            metadata["frozen_tool_outputs_preview"] = canonical[:256]

        def add(edge, feats, labels, passing=None):
            md = dict(metadata)
            if passing is not None:
                md["passing"] = passing
            rows.setdefault((edge, tid), {"edge": edge, "task_id": tid, "split": split,
                                          "features": {**feats, **extra}, "labels": labels, "metadata": md})

        ok = _succeeded(done, dd) if done else True
        lineage = list(dd.get("delegation_lineage") or [])
        final = dd.get("final_answer_role")
        cand = window((dd.get("work") or {}).get("answer") if isinstance(dd.get("work"), dict) else None, 400)
        cand_f = {"candidate_answer": cand} if cand is not None else {}
        if route and done:
            gate = rd.get("decision_model_gate") or {}
            cats = gate.get("catalogues") or []
            tier = cats[-1].get("route_tier") if cats and isinstance(cats[-1], dict) else None
            if correct is True:
                tier = ROLE_TO_TIER.get(final) or tier
            elif not tier and ok:
                tier = ROLE_TO_TIER.get(final)
            if tier:
                feats = {k: rd.get(k) for k in ("difficulty_band", "difficulty_score", "factual_risk_band",
                                                "factual_risk_score", "active_requests", "memrl_top_role",
                                                "memrl_priors_supplied", "workload_class", "request_priority")}
                feats["prompt_chars"] = _prompt_chars(rd, dd)
                add("ingress", feats, {"route_tier": tier, "thinking_tier": thinking_tier(gate, dd)})
        if not done:
            continue
        gate_u = dd.get("uncertainty_gate")
        if (lineage[:1] == ["frontdoor"] or (not lineage and dd.get("producer_role") == "frontdoor")
                or gate_u):
            base = not t["esc"] and final in (None, "frontdoor") and not specialists \
                and (gate_u or {}).get("action", "accept") == "accept"
            acc = (correct is True and base) if correct is not None else (ok and base)
            su = (gate_u or {}).get("summary") or {}
            add("post_frontdoor", {"uncertainty_score": su.get("uncertainty_score"),
                                   "mean_logprob": su.get("mean_logprob"), "min_logprob": su.get("min_logprob"),
                                   "answer_chars": dd.get("answer_chars"),
                                   "tokens_generated": dd.get("tokens_generated"), **_ctx(route), **cand_f},
                {"decision": "accept" if acc else "escalate"})
        if "architect_general" in lineage or dd.get("producer_role") == "architect_general":
            label, passing = ("delegate" if specialists else "direct"), None
            if correct is not None:
                if specialists:
                    label, passing = "delegate", correct is True
                elif correct is True:
                    label, passing = "direct", True
                elif group_key in deleg_ok:
                    label, passing = "delegate", True
                else:
                    label, passing = "direct", False
            add("phase_a", {**_ctx(route, True), "difficulty_score": rd.get("difficulty_score"),
                            "factual_risk_score": rd.get("factual_risk_score"),
                            "memrl_top_role": rd.get("memrl_top_role"),
                            "prompt_chars": _prompt_chars(rd, dd)},
                {"decision": label}, passing)
        if specialists:
            first = next(i for i, r in enumerate(lineage) if r not in NON_SPECIALIST)
            multi = len(specialists) >= 2 or "architect_general" in lineage[first + 1:]
            redo = (correct is not True or multi) if correct is not None else (not ok or multi)
            add("post_specialist", {"specialist": specialists[0], **_ctx(route),
                                    "answer_chars": dd.get("answer_chars"),
                                    "prompt_eval_ms": dd.get("prompt_eval_ms"),
                                    "generation_ms": dd.get("generation_ms"), **cand_f},
                {"decision": "reinvestigate" if redo else "finalize"})
    if stats is not None:
        stats["journal_matched_rows"] = sum(1 for i in info.values() if i["match"] is not None)
        stats["prompt_pool_matched_rows"] = pool_hits
        stats["holdout_tiers"] = sorted(holdout_tiers)
        stats["holdout_group_keys"] = len(hg)
    return list(rows.values())


def select_best_of_n_teachers(recs: list[dict], both_classes: bool = False,
                              journal_supplied: bool = False) -> list[dict]:
    def cost(row):
        c = row.get("metadata", {}).get("token_cost")
        return c if isinstance(c, (int, float)) else float("inf")

    if both_classes:
        buckets: dict[tuple, list] = {}
        for row in recs:
            meta = row.get("metadata", {})
            gk = meta.get("group_key", row["task_id"])
            edge = row["edge"]
            if edge == "ingress":
                good = meta.get("correct") is True if journal_supplied else (
                    meta.get("correct") is True or (meta.get("correct") is None and meta.get("passing", False)))
                key = (edge, gk)
                rank = (_tier_rank(row["labels"].get("route_tier")), cost(row), str(row["task_id"]))
            elif edge == "phase_a":
                good = meta.get("passing", False)
                key = (edge, gk)
                rank = (cost(row), str(row["task_id"]))
            else:
                good = (meta.get("correct") is not None) if journal_supplied else True
                key = (edge, gk, json.dumps(row["labels"], sort_keys=True))
                rank = (cost(row), str(row["task_id"]))
            if good:
                buckets.setdefault(key, []).append((rank, row))
        return [min(v, key=lambda x: x[0])[1] for _, v in sorted(buckets.items())]

    groups = {}
    for row in recs:
        meta = row.get("metadata", {})
        if meta.get("passing", False):
            groups.setdefault((row["edge"], meta.get("group_key", row["task_id"])), []).append(row)

    def rank(row):
        meta = row.get("metadata", {})
        reward, c = meta.get("reward"), meta.get("token_cost")
        return (-(reward if isinstance(reward, (int, float)) else 0),
                c if isinstance(c, (int, float)) else float("inf"), str(row["task_id"]))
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
    ap.add_argument("--holdout-tier", type=int, action="append", default=[])
    ap.add_argument("--prompt-pool-jsonl")
    a = ap.parse_args(argv)
    if not a.audit_only and not a.out_dir:
        ap.error("--out-dir required unless --audit-only")
    files = expand(a.progress_jsonl)
    journal = load_journal(a.journal_jsonl) if a.journal_jsonl and Path(a.journal_jsonl).is_file() else None
    pool = a.prompt_pool_jsonl if a.prompt_pool_jsonl and Path(a.prompt_pool_jsonl).is_file() else None
    stats: dict = {}
    recs = records(build(read_events(files, a.min_timestamp), a.seed), a.seed, journal, pool,
                   a.holdout_tier, stats)
    if a.best_of_n:
        recs = select_best_of_n_teachers(recs, both_classes=True, journal_supplied=journal is not None)
    summary = summarize(recs, a.min_rows_per_edge)
    summary.update(stats)
    summary["progress_files"] = [str(f) for f in files]
    if journal is not None:
        summary["journal_rows"] = journal["rows"]
    if not a.audit_only:
        summary = write_all(recs, Path(a.out_dir), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
