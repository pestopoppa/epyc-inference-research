#!/usr/bin/env python3
"""ESC-QSA-VERBATIM-SLICE-SCREEN-1: Path 2 Stage A, offline 0-GPU QSA verbatim slicing screen.

Gates (fail closed, nothing fabricated):
  A0 provenance : CAP-A manifest docs vs photon_v3_longctx_docs.json (sha256 + est_tokens) and the
                  token/offset map. Exact token IDs need the tokenizer runtime; if absent -> BLOCKED.
  A1 parity     : replay sum_h relu(q.k) from stored FP16 q-tail/k vs uniprefill scores on causally
                  eligible blocks only (4b+3 <= t), |err| <= 1e-3 (+1e-4*|ref|, spec A1 rule).
  A2 replay     : 60 dev + 120 held-out labelled tasks at 10/20/30% keep, 4-tok vs 64-tok span grouping,
                  vs pure QSA / BM25 / EG2 / recency / DCP-6 / oracle. Needs --tasks; absent -> BLOCKED.
Verdicts: GO | DROP | BLOCKED_*. The core selection logic is pure Python (numpy only for parity).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

RATIO = 4
GROUP = 16  # 16 native 4-token blocks = 64 tokens
KEEPS = (0.10, 0.20, 0.30)
PRIMARY_KEEP = 0.20
ABS_TOL, REL_TOL = 1e-3, 1e-4
LAYERS = tuple(range(3, 40, 4))
CAPS = Path("/mnt/raid0/llm/tmp/colab_results/qsa_wave6_captures")
DOCS = Path("/mnt/raid0/llm/tmp/s4_wave5_stage/photon_v3_longctx_docs.json")
GATES = {"token_recall": 0.95, "all_span_recall": 0.90, "delta_pp": 5.0}
BASELINES = ("pure_qsa", "bm25", "eg2", "recency", "dcp6")


# ---------------- causal indexing / parity ----------------
def n_eligible_blocks(t: int, nb: int | None = None) -> int:
    """Complete blocks visible to query position t: blocks b with 4b+3 <= t."""
    n = (t - (RATIO - 1)) // RATIO + 1 if t >= RATIO - 1 else 0
    return n if nb is None else min(n, nb)


def is_eligible(b: int, t: int) -> bool:
    return RATIO * b + RATIO - 1 <= t


def parity_ok(ref: float, got: float) -> bool:
    return math.isfinite(ref) and math.isfinite(got) and abs(ref - got) <= ABS_TOL + REL_TOL * abs(ref)


# ---------------- grouping / selection ----------------
def group_spans(block_scores: list[float], group: int = GROUP, agg: str = "max") -> list[tuple[int, int, float]]:
    """Group native blocks into spans [start_blk,end_blk) with aggregated score. group=1 -> native."""
    out = []
    for s in range(0, len(block_scores), group):
        seg = block_scores[s:s + group]
        sc = max(seg) if agg == "max" else sum(seg) / len(seg)
        out.append((s, s + len(seg), sc))
    return out


def select_spans(spans, pins: set[int], budget_blocks: int, n_blocks: int) -> set[int]:
    """Mandatory pins first (never dropped, may exceed budget -> flagged by caller), then best spans."""
    chosen = set(pins)
    for s, e, _ in sorted(spans, key=lambda x: (-x[2], x[0])):
        if len(chosen) >= budget_blocks:
            break
        add = [b for b in range(s, e) if b not in chosen]
        if len(chosen) + len(add) > budget_blocks:
            add = add[:budget_blocks - len(chosen)]
        chosen.update(add)
    return {b for b in chosen if 0 <= b < n_blocks}


def span_blocks(spans_tok) -> set[int]:
    """Token spans [s,e) -> covering native block ids."""
    out: set[int] = set()
    for s, e in spans_tok:
        if e > s:
            out.update(range(s // RATIO, (e - 1) // RATIO + 1))
    return out


# ---------------- baselines (all return per-block scores) ----------------
def _tok(s: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", s.lower())


def bm25_scores(block_texts: list[str], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [_tok(x) for x in block_texts]
    n = len(docs)
    avg = (sum(len(d) for d in docs) / n) or 1.0
    df: dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    q = set(_tok(query))
    out = []
    for d in docs:
        tf: dict[str, int] = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        sc = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                sc += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        out.append(sc)
    return out


def recency_scores(n_blocks: int) -> list[float]:
    return [float(i) for i in range(n_blocks)]


def method_ranking(method: str, task: dict) -> list[float] | None:
    """Per-block score for a method; None = NA (never treated as zero)."""
    n = len(task["block_texts"])
    if method == "pure_qsa":
        return task.get("qsa_block_scores")
    if method == "bm25":
        return bm25_scores(task["block_texts"], task["query"])
    if method == "eg2":
        return task.get("eg2_block_scores")  # cached matching embeddings only; never call :8090
    if method in ("recency", "dcp6"):
        return recency_scores(n)
    if method == "oracle":
        req = span_blocks(task["required_spans"])
        return [1.0 if i in req else 0.0 for i in range(n)]
    raise ValueError(method)


def keep_set(method: str, task: dict, keep: float, group: int) -> set[int] | None:
    sc = method_ranking(method, task)
    if sc is None:
        return None
    n = len(sc)
    pins = span_blocks(task.get("mandatory_spans", [])) if method != "pure_qsa_unpinned" else set()
    if method == "recency":
        pins = set()  # recency baseline is plain; DCP-6 carries edit-site pins
    budget = max(1, int(round(keep * n)))
    return select_spans(group_spans(sc, group), pins, budget, n)


def task_metrics(task: dict, kept: set[int]) -> dict:
    req = [span_blocks([s]) for s in task["required_spans"]]
    tot = sum(len(r) for r in req) or 1
    hit = sum(len(r & kept) for r in req)
    return {
        "token_recall": hit / tot,
        "all_spans": 1.0 if req and all(r <= kept for r in req) else 0.0,
        "mandatory_ok": 1.0 if span_blocks(task.get("mandatory_spans", [])) <= kept else 0.0,
    }


# ---------------- evaluation / statistics ----------------
def evaluate(tasks: list[dict], methods, keeps=KEEPS, groups=(1, GROUP)):
    res: dict = {}
    for m in methods:
        for g in groups:
            for kp in keeps:
                rows = []
                for t in tasks:
                    ks = keep_set(m, t, kp, g)
                    rows.append(None if ks is None else task_metrics(t, ks))
                key = f"{m}|g{g}|k{kp:.2f}"
                if any(r is None for r in rows):
                    res[key] = {"status": "NA", "n": len(rows)}
                    continue
                res[key] = {
                    "status": "OK", "n": len(rows),
                    "token_recall": sum(r["token_recall"] for r in rows) / len(rows),
                    "all_spans": sum(r["all_spans"] for r in rows) / len(rows),
                    "mandatory_ok": sum(r["mandatory_ok"] for r in rows) / len(rows),
                    "per_task_all_spans": [r["all_spans"] for r in rows],
                }
    return res


def cluster_bootstrap_lb95(deltas: list[float], clusters: list[str], reps: int = 10000, seed: int = 0):
    """One-sided 95% lower bound of mean paired delta, resampling episode clusters."""
    by: dict[str, list[float]] = {}
    for d, c in zip(deltas, clusters):
        by.setdefault(c, []).append(d)
    keys = sorted(by)
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        s = c = 0.0
        for _k in keys:
            v = by[keys[rng.randrange(len(keys))]]
            s += sum(v)
            c += len(v)
        means.append(s / c)
    means.sort()
    return means[int(0.05 * reps)]


def verdict_logic(*, provenance_ok: bool, parity_ok_flag: bool, tasks_ok: bool,
                  token_recall=None, all_span=None, delta_pp=None, lb95=None) -> tuple[str, str]:
    """Fail-closed: any unmet prerequisite -> BLOCKED_*; metrics must all be present and pass for GO."""
    if not parity_ok_flag:
        return "BLOCKED_PARITY", "score replay parity > 1e-3 or not run"
    if not provenance_ok:
        return "BLOCKED_PROVENANCE", "document/token offset map not recoverable"
    if not tasks_ok:
        return "BLOCKED_NO_EVIDENCE_TASKS", "60 dev + 120 held-out labelled tasks unavailable"
    if None in (token_recall, all_span, delta_pp, lb95):
        return "BLOCKED_INCOMPLETE_METRICS", "a comparator or metric is NA"
    if (token_recall >= GATES["token_recall"] and all_span >= GATES["all_span_recall"]
            and delta_pp >= GATES["delta_pp"] and lb95 > 0):
        return "GO", "all gates met at 20% keep"
    return "DROP", "gate(s) missed at 20% keep"


# ---------------- A0 / A1 against real CAP-A ----------------
def a0_provenance(caps: Path, docs_path: Path) -> dict:
    out: dict = {"docs_json": str(docs_path), "docs_json_present": docs_path.exists()}
    man = json.loads((caps / "cap_a_manifest.json").read_text())
    out["manifest_pins"] = {k: (k in man) for k in ("tokenizer", "tokenizer_revision", "docs_sha256", "token_ids", "offset_map")}
    if not docs_path.exists():
        out.update(ok=False, reason="photon_v3_longctx_docs.json missing")
        return out
    docs = {d["doc_id"]: d for d in json.loads(docs_path.read_text())["docs"]}
    out["ctx"] = {}
    for ctx, c in man["ctx"].items():
        miss = [d for d in c["docs"] if d not in docs]
        sha_ok = [hashlib.sha256(docs[d]["text"].encode()).hexdigest() == docs[d]["sha256"] for d in c["docs"] if d in docs]
        est = sum(docs[d]["est_tokens"] for d in c["docs"] if d in docs)
        out["ctx"][ctx] = {"tokens": c["tokens"], "docs": len(c["docs"]), "missing_docs": miss,
                           "doc_text_sha256_match": bool(sha_ok) and all(sha_ok),
                           "sum_est_tokens": est, "est_covers_ctx": est >= c["tokens"]}
    try:
        import tokenizers  # noqa: F401
        tok_rt = True
    except ImportError:
        try:
            import transformers  # noqa: F401
            tok_rt = True
        except ImportError:
            tok_rt = False
    out["tokenizer_runtime_available"] = tok_rt
    reasons = []
    if not tok_rt:
        reasons.append("no tokenizer runtime (tokenizers/transformers) in available envs; exact token IDs/offsets not reproducible")
    if not out["manifest_pins"]["tokenizer_revision"]:
        reasons.append("manifest pins no tokenizer revision")
    reasons.append("capture wrote no token IDs / byte-offset ledger; est_tokens is only an estimate")
    out["ok"] = False
    out["reason"] = "; ".join(reasons)
    return out


def a1_parity(caps: Path, sample_blocks: int = 4096, seed: int = 0) -> dict:
    import numpy as np
    rng = np.random.default_rng(seed)
    out: dict = {"tolerance": {"abs": ABS_TOL, "rel": REL_TOL}, "ctx": {}}
    ok_all = True
    for ctx, T in (("32k", 32768), ("256k", 262144)):
        lg = np.load(caps / "liger" / f"{ctx}.npz")
        res = {"layers": {}, "queries": 128, "T": T}
        for L in LAYERS:
            sc = np.load(caps / "uniprefill" / f"layer_{L}_{ctx}.npz")["scores"]
            qt = lg[f"qtail_{L}"][-sc.shape[0]:].astype(np.float32)
            k = lg[f"k_{L}"]
            nb = k.shape[0]
            pick = np.unique(np.concatenate([rng.choice(nb, min(sample_blocks, nb), replace=False), np.arange(max(0, nb - 64), nb)]))
            kk = k[pick].astype(np.float32)
            ref = np.maximum(np.einsum("thd,bd->thb", qt, kk), 0).sum(1)
            t = T - sc.shape[0] + np.arange(sc.shape[0])
            elig = (RATIO * pick[None, :] + RATIO - 1) <= t[:, None]
            got = sc[:, pick]
            err = np.abs(ref - got)
            bad = elig & ~(err <= ABS_TOL + REL_TOL * np.abs(ref))
            # q-tail identity: the last 256 prefill rows must equal q[-256:]
            qid = bool(np.array_equal(lg[f"q_{L}"][-256:], lg[f"qtail_{L}"]))
            res["layers"][str(L)] = {
                "eligible_checked": int(elig.sum()), "ineligible_future_blocks_excluded": int((~elig).sum()),
                "violations": int(bad.sum()), "max_abs_err_eligible": float(err[elig].max()) if elig.any() else None,
                "finite": bool(np.isfinite(got[elig]).all()) if elig.any() else None, "qtail_equals_q_last256": qid,
            }
            ok_all &= int(bad.sum()) == 0 and qid
        out["ctx"][ctx] = res
    out["ok"] = bool(ok_all)
    return out


def sign(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def a2_tasks(path: str | None) -> tuple[bool, list[dict], str]:
    if not path or not Path(path).exists():
        return False, [], "no labelled evidence task file (60 dev + 120 held-out) exists; none fabricated"
    tasks = json.loads(Path(path).read_text())["tasks"]
    dev = sum(t["split"] == "dev" for t in tasks)
    held = sum(t["split"] == "heldout" for t in tasks)
    if (dev, held) != (60, 120):
        return False, tasks, f"task counts dev={dev} heldout={held}, need 60/120"
    return True, tasks, "ok"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--caps", default=str(CAPS))
    ap.add_argument("--docs", default=str(DOCS))
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    prov = a0_provenance(Path(a.caps), Path(a.docs))
    try:
        par = a1_parity(Path(a.caps))
    except Exception as e:  # missing numpy / tensors -> blocked, never faked
        par = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    tasks_ok, tasks, tmsg = a2_tasks(a.tasks)
    v, why = verdict_logic(provenance_ok=bool(prov.get("ok")), parity_ok_flag=bool(par.get("ok")), tasks_ok=tasks_ok)
    rec = {
        "schema": "epyc.esc_qsa_verbatim_slice_screen.v1", "task": "ESC-QSA-VERBATIM-SLICE-SCREEN-1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "gpu": 0,
        "verdict": v, "reason": why,
        "gates": {**GATES, "primary_keep": PRIMARY_KEEP, "parity_tol": ABS_TOL, "causal": "4b+3<=t"},
        "a0_provenance": prov, "a1_parity": par,
        "a2_replay": {"status": "RUN" if tasks_ok else "NOT_RUN", "reason": tmsg,
                      "comparators": list(BASELINES) + ["oracle"], "keeps": list(KEEPS), "groupings_tokens": [4, 64]},
        "stage_b_gate": "Stage B (:8070/:8083 QSA score export) NOT authorized" if v != "GO" else "Stage B authorized",
        "no_fabrication": True,
    }
    rec["signature_sha256"] = sign({k: x for k, x in rec.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(v, why, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
