#!/usr/bin/env python3
"""HARNESS-LOWBIT-TRACE-CENSUS-1: zero-decode offline census of archived reasoning traces.

Compares weight-only low-bit GGUF quants against Q8_0 using only saved
``per_question.jsonl`` captures.  No inference is performed and no trace is
ever synthesised: if matched (same model family, same prompt id) low-bit/Q8_0
raw text is missing the verdict is INSUFFICIENT_ARCHIVED_TRACES.

Token offsets are in *proxy tokens* (regex word/punct units), since archived
rows carry no per-token ids.  CTIR uses ``completion_tokens`` where present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import defaultdict

THINK_CLOSE = "</think>"
IM_END = "<|im_end|>"
NGRAM = 20
WINDOW = 1024
SPIRAL_MIN_HITS = 3
SPIRAL_PHRASES = re.compile(
    r"\bwait\b|let me double[- ]check|\bre-?verify\b|let'?s check again|let me re-?check|"
    r"let me verify|double[- ]check(?:ing)?\b|let me recheck",
    re.I,
)
# Pre-declared verdict thresholds (frozen before the run).
MIN_PAIRED_TRACES = 30          # matched lowbit/Q8_0 rows with raw text, per family pair
GO_NONTERM_DELTA = 0.05         # lowbit non-termination rate minus Q8_0 rate (absolute)
GO_CTIR_MEDIAN = 1.25           # median lowbit CTIR
GO_RESCUE_FRACTION = 0.5        # recoverable / loop-detected non-terminated traces
VERDICT_QUANTS = {"Q4_K_M", "IQ4_XS", "IQ3"}  # exactly-labelled low-bit quants only
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text):
    return TOKEN_RE.findall(text)


def real_boundary(text):
    """Split at the first real ``</think>``; ``<|im_end|>`` is never a boundary."""
    i = text.find(THINK_CLOSE)
    if i < 0:
        return None, text
    return text[:i], text[i + len(THINK_CLOSE):]


def find_loop_onset(tokens, n=NGRAM, window=WINDOW):
    """Index (exclusive end, in tokens) where the first n-gram repeats within `window` tokens.

    A repeat is an n-gram starting at j whose identical twin started at i with
    0 < j - i <= window.  Onset = j + n (the token after the repeat completes).
    """
    last = {}
    for j in range(len(tokens) - n + 1):
        g = tuple(tokens[j:j + n])
        i = last.get(g)
        if i is not None and j - i <= window:
            return j + n
        last[g] = j
    return None


def answer_patterns(answer):
    if answer is None:
        return None
    a = str(answer).strip()
    if not a:
        return None
    if len(a) == 1:
        e = re.escape(a)
        return re.compile(rf"(?:answer|option|choice|correct)(?:\s+is)?\W{{0,12}}\(?{e}\b|\({e}\)", re.I)
    return re.compile(r"(?<![\w.])" + re.escape(a) + r"(?![\w])", re.I)


def first_answer_char(reasoning, answer):
    pat = answer_patterns(answer)
    if pat is None:
        return None
    m = pat.search(reasoning)
    return m.start() if m else None


def analyze_trace(text, *, answer=None, capped=False, completion_tokens=None):
    """Analyse one trace. All offsets are proxy tokens unless noted."""
    text = text or ""
    reasoning, after = real_boundary(text)
    has_close = reasoning is not None
    body = text if reasoning is None else reasoning
    im_end_only = (IM_END in text) and not has_close
    final_present = bool(after.strip()) if has_close else (not capped and bool(text.strip()))
    non_term = bool(capped) and not (has_close and bool(after.strip()))
    toks = tokenize(body)
    n = len(toks)
    # ensure the answer hunt excludes the final emitted answer when there is no tag
    hunt = body
    if not has_close and not capped:
        k = body.lower().rfind("answer")
        hunt = body[:k] if k > 0 else body
    fc = first_answer_char(hunt, answer)
    far = None
    if fc is not None:
        far = len(tokenize(hunt[:fc]))
    commit_gap = (n - far) if far is not None else None
    onset = find_loop_onset(toks)
    spiral_hits = 0
    if fc is not None:
        spiral_hits = len(SPIRAL_PHRASES.findall(hunt[fc:]))
    scale = (completion_tokens / len(tokenize(text))) if completion_tokens and text else None
    tta = None
    if completion_tokens:
        frac = (len(body) / len(text)) if text else 1.0
        tta = completion_tokens * frac
    return {
        "has_real_think_close": has_close,
        "im_end_without_think_close": im_end_only,
        "final_answer_present": final_present,
        "non_termination": non_term,
        "reasoning_proxy_tokens": n,
        "first_answer_arrival_tokens": far,
        "commit_gap_tokens": commit_gap,
        "loop_onset_tokens": onset,
        "verification_spiral_hits": spiral_hits,
        "verification_spiral": spiral_hits >= SPIRAL_MIN_HITS,
        "tokens_to_answer": tta,
        "tok_scale": scale,
    }


def ctir(tokens_to_answer, baseline):
    if not tokens_to_answer or not baseline:
        return None
    return tokens_to_answer / baseline


def commit_on_loop_replay(rows):
    """Replay Alimaskina commit-on-loop: force ``</think>`` (never ``<|im_end|>``) at loop onset.

    Operates on analyzer dicts. Recoverable iff answer arrived strictly before onset.
    Tokens saved = reasoning length - onset (proxy tokens), for non-terminated traces.
    """
    looped = [r for r in rows if r["loop_onset_tokens"] is not None]
    nonterm_loop = [r for r in looped if r["non_termination"]]
    rec = [r for r in nonterm_loop
           if r["first_answer_arrival_tokens"] is not None
           and r["first_answer_arrival_tokens"] < r["loop_onset_tokens"]]
    saved = sum(r["reasoning_proxy_tokens"] - r["loop_onset_tokens"] for r in rec)
    term_loop = [r for r in looped if not r["non_termination"]]
    premature = [r for r in term_loop
                 if r["first_answer_arrival_tokens"] is None
                 or r["first_answer_arrival_tokens"] >= r["loop_onset_tokens"]]
    return {
        "forced_token": THINK_CLOSE,
        "loops_detected": len(looped),
        "nonterminated_with_loop": len(nonterm_loop),
        "recoverable_nonterminated": len(rec),
        "recoverable_fraction_of_looped_nonterminated": (len(rec) / len(nonterm_loop)) if nonterm_loop else None,
        "tokens_saved_proxy": saved,
        "terminated_traces_with_loop": len(term_loop),
        "terminated_premature_cut_risk": len(premature),
    }


def decide_verdict(pairs, nonterm_delta=None, ctir_median=None, rescue_fraction=None):
    """pairs = number of matched lowbit/Q8_0 rows with raw text in the best family pair."""
    if pairs < MIN_PAIRED_TRACES:
        return "INSUFFICIENT_ARCHIVED_TRACES"
    if nonterm_delta is None or ctir_median is None:
        return "INSUFFICIENT_ARCHIVED_TRACES"
    rescue_ok = rescue_fraction is not None and rescue_fraction >= GO_RESCUE_FRACTION
    if (nonterm_delta >= GO_NONTERM_DELTA or ctir_median >= GO_CTIR_MEDIAN) and rescue_ok:
        return "GO"
    return "STOP"


# ---------------------------------------------------------------- source scan
def detect_quant(label):
    s = label.lower()
    if re.search(r"iq4[_-]?xs", s):
        return "IQ4_XS"
    if re.search(r"iq3", s):
        return "IQ3"
    if re.search(r"iq2", s):
        return "IQ2_M"
    if re.search(r"q4[_-]?k[_-]?m", s):
        return "Q4_K_M"
    if re.search(r"q4", s):
        return "Q4_UNSPECIFIED"
    if re.search(r"q8", s):
        return "Q8_0"
    return "UNKNOWN"


def detect_family(label):
    s = label.lower()
    for key, fam in (("122b", "122b"), ("flashnext", "q38fn"), ("q38fn", "q38fn"),
                     ("35b", "35b-a3b"), ("27b", "27b"), ("laguna", "laguna")):
        if key in s:
            return fam
    return "other"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def discover(roots):
    found = []
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if not x.startswith("wt-") and x != ".git"]
            if "per_question.jsonl" in files:
                found.append(os.path.join(d, "per_question.jsonl"))
    return sorted(found)


def has_raw_text(row):
    return len(row.get("response") or "") > 0 or len(row.get("reasoning") or "") > 0


def row_trace(row):
    r = row.get("reasoning") or ""
    resp = row.get("response") or ""
    if r and THINK_CLOSE not in r and THINK_CLOSE not in resp:
        return r + THINK_CLOSE + resp if resp else r
    return resp if not r else r + resp


def capped_of(row):
    return bool(row.get("truncated")) or row.get("finish_reason") == "length"


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def run_census(roots):
    files = discover(roots)
    seen_hash, dup, sources = {}, [], []
    recs = []
    for p in files:
        h = sha256_file(p)
        if h in seen_hash:
            dup.append({"path": p, "sha256": h, "duplicate_of": seen_hash[h]})
            continue
        seen_hash[h] = p
        n_rows = n_raw = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                n_rows += 1
                if not has_raw_text(row):
                    continue
                n_raw += 1
                label = (row.get("arm") or "") + "|" + p
                recs.append({
                    "file": p, "arm": row.get("arm"), "suite": row.get("suite"), "id": row.get("id"),
                    "quant": detect_quant(row.get("arm") or p), "family": detect_family(label),
                    "row": row,
                })
        sources.append({"path": p, "sha256": h, "rows": n_rows, "rows_with_raw_text": n_raw})

    # baselines: Q8_0 terminated completion tokens per (family, suite) and paired by id
    q8_by_id = defaultdict(dict)
    q8_term = defaultdict(list)
    for r in recs:
        if r["quant"] != "Q8_0":
            continue
        row = r["row"]
        key = (r["family"], r["suite"])
        if not capped_of(row) and row.get("completion_tokens"):
            q8_term[key].append(row["completion_tokens"])
        q8_by_id[key].setdefault(r["id"], row.get("completion_tokens"))

    analyzed = []
    for r in recs:
        row = r["row"]
        a = analyze_trace(row_trace(row), answer=row.get("extracted") if row.get("extracted") else row.get("expected"),
                          capped=capped_of(row), completion_tokens=row.get("completion_tokens"))
        key = (r["family"], r["suite"])
        paired = q8_by_id[key].get(r["id"]) if r["quant"] != "Q8_0" else None
        if paired:
            base, kind = paired, "paired_q8_same_family_same_id"
        elif q8_term[key]:
            base, kind = statistics.median(q8_term[key]), "median_terminated_q8_same_family_suite"
        else:
            # no Q8 anywhere for this family+suite: fall back to the arm's own terminated median
            pool = [x["row"].get("completion_tokens") for x in recs
                    if x["arm"] == r["arm"] and x["suite"] == r["suite"]
                    and not capped_of(x["row"]) and x["row"].get("completion_tokens")]
            base, kind = (statistics.median(pool) if pool else None), "median_terminated_own_arm"
        a["ctir"] = ctir(a["tokens_to_answer"], base)
        a["ctir_baseline_kind"] = kind
        a["paired_with_q8"] = kind.startswith("paired")
        a.update(quant=r["quant"], family=r["family"], arm=r["arm"], suite=r["suite"])
        analyzed.append(a)

    by_quant = defaultdict(list)
    for a in analyzed:
        by_quant[a["quant"]].append(a)

    def summarize(rows):
        nt = [r for r in rows if r["non_termination"]]
        fa = [r for r in rows if r["first_answer_arrival_tokens"] is not None]
        return {
            "n_traces": len(rows),
            "non_termination_n": len(nt),
            "non_termination_rate": len(nt) / len(rows) if rows else None,
            "im_end_without_think_close_n": sum(r["im_end_without_think_close"] for r in rows),
            "real_think_close_n": sum(r["has_real_think_close"] for r in rows),
            "ctir_median": med([r["ctir"] for r in rows]),
            "ctir_paired_n": sum(1 for r in rows if r["paired_with_q8"] and r["ctir"] is not None),
            "first_answer_found_n": len(fa),
            "first_answer_arrival_median": med([r["first_answer_arrival_tokens"] for r in fa]),
            "commit_gap_median": med([r["commit_gap_tokens"] for r in fa]),
            "loop_onset_n": sum(r["loop_onset_tokens"] is not None for r in rows),
            "verification_spiral_n": sum(r["verification_spiral"] for r in rows),
            "commit_on_loop_rescue": commit_on_loop_replay(rows),
            # path-finding failure: nonterminated and answer never seen; commitment failure: seen but not committed
            "pathfinding_failure_n": sum(1 for r in nt if r["first_answer_arrival_tokens"] is None),
            "commitment_failure_n": sum(1 for r in nt if r["first_answer_arrival_tokens"] is not None),
        }

    per_quant = {q: summarize(v) for q, v in sorted(by_quant.items())}

    # matched pair census: (family, lowbit quant) vs Q8_0 same family, same suite+id
    pairs = []
    fam_quants = defaultdict(set)
    for a in analyzed:
        fam_quants[a["family"]].add(a["quant"])
    requested = [("35b-a3b", "Q4_K_M"), ("q38fn", "IQ4_XS"), ("q38fn", "IQ3")]
    seen_pairs = set()
    for fam, qs in sorted(fam_quants.items()):
        for q in sorted(qs - {"Q8_0", "UNKNOWN"}):
            seen_pairs.add((fam, q))
    for fam, q in sorted(seen_pairs | set(requested)):
        lows = [a for a in analyzed if a["family"] == fam and a["quant"] == q]
        has_q8 = any(a["family"] == fam and a["quant"] == "Q8_0" for a in analyzed)
        n_paired = sum(1 for a in lows if a["paired_with_q8"])
        entry = {"family": fam, "lowbit_quant": q, "lowbit_traces": len(lows),
                 "q8_0_same_family_traces": sum(1 for a in analyzed if a["family"] == fam and a["quant"] == "Q8_0"),
                 "matched_pairs_with_raw_text": n_paired}
        if not lows or not has_q8 or n_paired == 0:
            entry["missing_raw_traces"] = {
                "lowbit_raw_text": not lows, "q8_0_raw_text_same_family": not has_q8,
                "matched_prompt_ids": n_paired == 0}
        entry["verdict_eligible"] = fam != "other" and q in VERDICT_QUANTS
        if n_paired >= MIN_PAIRED_TRACES and entry["verdict_eligible"]:
            q8 = [a for a in analyzed if a["family"] == fam and a["quant"] == "Q8_0"]
            nt_l = sum(a["non_termination"] for a in lows) / len(lows)
            nt_q = sum(a["non_termination"] for a in q8) / len(q8)
            entry["nonterm_delta"] = nt_l - nt_q
            entry["ctir_median_paired"] = med([a["ctir"] for a in lows if a["paired_with_q8"]])
            resc = commit_on_loop_replay(lows)
            entry["rescue_fraction"] = resc["recoverable_fraction_of_looped_nonterminated"]
        pairs.append(entry)

    usable = [p for p in pairs if p["verdict_eligible"] and p["matched_pairs_with_raw_text"] >= MIN_PAIRED_TRACES]
    best = max(usable, key=lambda p: p["matched_pairs_with_raw_text"]) if usable else None
    verdict = decide_verdict(best["matched_pairs_with_raw_text"] if best else 0,
                             best.get("nonterm_delta") if best else None,
                             best.get("ctir_median_paired") if best else None,
                             best.get("rescue_fraction") if best else None)
    return {
        "schema": "epyc.census.v1",
        "id": "HARNESS-LOWBIT-TRACE-CENSUS-1",
        "zero_decode": True,
        "roots_scanned": roots,
        "token_unit": "proxy_regex_tokens (offsets); CTIR from archived completion_tokens",
        "thresholds_predeclared": {
            "min_paired_traces": MIN_PAIRED_TRACES, "go_nonterm_delta": GO_NONTERM_DELTA,
            "go_ctir_median": GO_CTIR_MEDIAN, "go_rescue_fraction": GO_RESCUE_FRACTION,
            "ngram": NGRAM, "window_tokens": WINDOW, "spiral_min_hits": SPIRAL_MIN_HITS},
        "sources": sources,
        "duplicate_files_skipped": dup,
        "unique_files": len(sources),
        "total_traces_with_raw_text": len(analyzed),
        "per_quant": per_quant,
        "pair_census": pairs,
        "caveats": [
            "Archived rows are mostly enable_thinking=false CoT-in-response captures; real </think> exists only in a subset.",
            "No archived same-model low-bit vs Q8_0 pair for Qwen4-35B Q4_K_M or Q38FN IQ4_XS/IQ3 unless listed in pair_census with matched_pairs_with_raw_text>0.",
            "Arms whose quant cannot be read from arm/path labels are UNKNOWN and never treated as low-bit or Q8_0 pairs.",
            "Cross-model low-bit vs Q8_0 rows are descriptive only and never used for the verdict.",
        ],
        "verdict": verdict,
        "verdict_basis": best,
    }


DEFAULT_ROOTS = [
    "/mnt/raid0/llm/epyc-inference-research/artifacts",
    "/mnt/raid0/llm/epyc-inference-research/data",
    "/mnt/raid0/llm/tmp",
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", action="append", help="scan root (repeatable)")
    args = ap.parse_args(argv)
    out = run_census(args.root or DEFAULT_ROOTS)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True, default=str)
    print(f"verdict={out['verdict']} files={out['unique_files']} traces={out['total_traces_with_raw_text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
