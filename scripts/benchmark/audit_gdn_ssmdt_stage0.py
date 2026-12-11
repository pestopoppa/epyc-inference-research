#!/usr/bin/env python3
"""MEQ-GDN-SSMDT-BIAS-PROBE-1 Stage 0: offline trace audit (no inference).

Run: nice -n 19 taskset -c 84-87 python3 -I audit_gdn_ssmdt_stage0.py
"""
import collections, gzip, hashlib, json, os, re

CANON = "/mnt/raid0/llm/tmp/eir_wt_inf59_bellows/data"   # origin/main checkout
SCRATCH = "/mnt/raid0/llm/tmp"
OUT = "/mnt/raid0/llm/tmp/dec11_s2/MEQ-GDN-SSMDT-BIAS-PROBE-1-STAGE0.json"
PRIMARY = ("Qwen3.8-27B", "Qwen4-35B-A3B")
TEXT = ("response", "content", "output", "completion", "generated_text", "raw_output",
        "raw_response", "response_text", "output_text", "answer_text")
REASON = ("reasoning", "reasoning_content")
ITEM = ("task_id", "question_id", "q_idx", "qid", "problem_id", "item_id", "id", "prompt")


def model_of(s):
    s = s.lower()
    if re.search(r"flash[-_]?next|q38fn", s):
        return "Qwen3.8-Flash-Next (not in scope)"
    m = re.search(r"(?:qwen[-_ ]?|\bq)(3[._]?[568]|4)[-_]?(?!b\b)(\d+b(?:[-_]a\d+b)?)", s)
    if not m:
        return None
    v = m[1].replace("_", ".")
    v = v if "." in v or v == "4" else v[0] + "." + v[1]
    return f"Qwen{v}-{m[2].upper().replace('_', '-')}"


def periodic(a, min_p, max_p, copies, valid):
    """True if some unit of length p in [min_p,max_p] occurs `copies` times back to back."""
    n = len(a)
    for p in range(min_p, min(max_p, n // copies) + 1):
        need = (copies - 1) * p  # run of a[i]==a[i+p] this long; sampling every p cannot miss it
        i = 0
        while i < n - p:
            if a[i] != a[i + p]:
                i += p
                continue
            lo = hi = i
            while lo > 0 and a[lo - 1] == a[lo - 1 + p]:
                lo -= 1
            while hi < n - p and a[hi] == a[hi + p]:
                hi += 1
            if hi - lo >= need and valid(a[lo:lo + p]):
                return True
            i += ((hi - i) // p + 1) * p
    return False


def loops(text):
    text = re.sub(r"\s+", " ", text)
    # units without any letter (rules, table borders, digit padding) are ignored
    if periodic(text, 20, 1000, 4, lambda u: any(c.isalpha() for c in u)):
        return True
    words = text.split(" ")
    return periodic(words, 8, 300, 6, lambda u: any(c.isalpha() for w in u for c in w))


# detector self-check
assert loops("start " + "I will check the value again. " * 4)
assert loops("one two three four five six seven eight " * 6)
assert not loops("I will check the value again. " * 2 + "-" * 200)


def length_cut(r, v7):
    fr = r.get("finish_reason") or r.get("stop_reason")
    if isinstance(fr, str):
        return fr in ("length", "max_tokens", "limit")
    if r.get("stop_type") not in (None, ""):
        return r["stop_type"] == "limit"
    if "stopped_limit" in r:
        return bool(r["stopped_limit"])
    if v7 and isinstance(r.get("truncated"), bool):  # llama.cpp native `truncated` means prompt
        return r["truncated"]
    return None


def walk(o, ctx, v7, rows):
    if isinstance(o, dict):
        ctx = " ".join([ctx] + [str(o[k]) for k in ("model", "model_label", "model_registry",
                                "response_model", "gguf_path", "arm", "arm_id") if isinstance(o.get(k), str)])
        cut = length_cut(o, v7)
        if cut is not None and any(k in o for k in ITEM):
            full = [o[k] for k in TEXT if isinstance(o.get(k), str) and o[k]]
            full += [o[k] for k in REASON if isinstance(o.get(k), str) and o[k]]
            rows.append((ctx, cut, full))
            return
        for v in o.values():
            walk(v, ctx, v7, rows)
    elif isinstance(o, list):
        for v in o:
            walk(v, ctx, v7, rows)


def load(path, raw):
    t = (gzip.decompress(raw) if path.endswith(".gz") else raw).decode("utf-8", "replace")
    try:
        return json.loads(t)
    except ValueError:
        out = []
        for line in t.splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out


def files(root):
    for dp, ds, fs in os.walk(root):
        if root == SCRATCH:
            ds[:] = [d for d in ds if d not in ("node_modules", ".git", "site-packages", "dec11_s2",
                     "eir_wt_inf59_bellows") and not d.startswith((".venv", "df2-exl3"))]
        ds.sort()
        for f in sorted(fs):
            if re.search(r"\.(jsonl?|ndjson)(\.gz)?$", f):
                yield os.path.join(dp, f)


def main():
    seen, per_file, no_item = set(), [], collections.defaultdict(list)
    skipped = collections.Counter()
    for scope, root in (("canonical", CANON), ("scratch", SCRATCH)):
        for path in files(root):
            if os.path.getsize(path) > 3e8:
                skipped["over_300MB"] += 1
                continue
            raw = open(path, "rb").read()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                skipped["duplicate_content"] += 1
                continue
            seen.add(digest)
            pathmodel = model_of(path)
            # S3 phase-sampler rows are untagged; window3 llama_server.log loads Qwen4-35B-A3B-Q8_0
            if re.search(r"/s3_bulk_inference/[^/]+/qwen4_[^/]*rows", path):
                pathmodel = "Qwen4-35B-A3B"
            if not pathmodel and not re.search(rb"(?i)qwen[-_ ]?(3\.[568]|4-35)|q38|q36", raw):
                continue
            doc = load(path, raw)
            meta = doc.get("meta", {}) if isinstance(doc, dict) else {}
            filectx = " ".join(str(meta.get(k, "")) for k in ("models", "arm"))
            entries = collections.defaultdict(lambda: collections.Counter())
            # v7 quality-gate result: suite-level counts only, no per-item text/finish
            if isinstance(doc, dict) and isinstance(doc.get("suites"), list) and meta:
                m = model_of(filectx) or pathmodel
                for s in doc["suites"]:
                    cap = (s.get("capture") or {}) if isinstance(s, dict) else {}
                    if m and "length_cap_rows" in cap and cap.get("new_rows"):
                        c = entries[(m, "suite_counts")]
                        c["n"] += cap["new_rows"]
                        c["truncated"] += cap["length_cap_rows"]
                        c["union"] += cap["length_cap_rows"]
            if not entries:
                rows = []
                walk(doc, "", b"v7_quality_gate_capture" in raw, rows)
                for ctx, cut, texts in rows:
                    m = model_of(ctx) or model_of(filectx) or pathmodel
                    if not m:
                        skipped["rows_model_unattributed"] += 1
                        continue
                    c = entries[(m, "per_item")]
                    lp = any(loops(t) for t in texts)
                    c["n"] += 1
                    c["truncated"] += cut
                    c["with_text"] += bool(texts)
                    c["looping"] += lp
                    c["union"] += cut or lp
            if not entries:
                if pathmodel:
                    no_item[scope].append((pathmodel, os.path.relpath(path, root)))
                continue
            for (m, kind), c in entries.items():
                rel = os.path.relpath(path, root)
                # not quality evals: hang screens, bad/uncalibrated archives, throughput/speculation cells, probes
                stress = bool(re.search(r"hang_screen|confounded|uncalibrated|diag|smoke|inf61-|np_context|mtp_ab|nmax_sweep|dflash2_np1|forensics|gate_out|ch21-|-bank-|long-context-|lsa-", rel))
                per_file.append(dict(scope=scope, file=rel, model=m, kind=kind, stress_run=stress,
                                     n=c["n"], truncated=c["truncated"], looping=c["looping"],
                                     n_with_text=c["with_text"], union=c["union"],
                                     union_rate=round(c["union"] / c["n"], 4)))

    def agg(sel):
        c = collections.Counter()
        for r in sel:
            for k in ("n", "truncated", "looping", "union", "n_with_text"):
                c[k] += r[k]
        d = dict(c)
        d["files"] = len(sel)
        if c["n"]:
            d["union_rate"] = round(c["union"] / c["n"], 4)
        return d

    summary = {}
    for scope in ("canonical", "scratch", "all"):
        for variant in ("eval_only", "incl_stress"):
            sel = [r for r in per_file if (scope == "all" or r["scope"] == scope)
                   and (variant == "incl_stress" or not r["stress_run"])]
            d = {m: agg([r for r in sel if r["model"] == m]) for m in sorted({r["model"] for r in sel} | set(PRIMARY))}
            d["AGGREGATE_primary"] = agg([r for r in sel if r["model"] in PRIMARY])
            summary[f"{scope}/{variant}"] = d

    base = summary["all/eval_only"]
    cover = {m: base[m].get("n", 0) for m in PRIMARY}
    rates = {m: base[m].get("union_rate") for m in PRIMARY}
    if any(cover[m] >= 20 and rates[m] >= 0.05 for m in PRIMARY):
        verdict = "PROCEED_STAGE1"
    elif all(cover[m] >= 20 for m in PRIMARY):
        verdict = "STOP_DROP"
    else:
        verdict = "INSUFFICIENT_TRACE_COVERAGE"
    per_model = {m: "INSUFFICIENT_TRACE_COVERAGE" if cover[m] < 20 else
                 "PROCEED_STAGE1" if rates[m] >= 0.05 else "STOP_DROP" for m in PRIMARY}
    # sensitivity: Qwen3.8-27B on full benchmark suites only (no regen/recapture reruns, no probes)
    core = agg([r for r in per_file if r["model"] == "Qwen3.8-27B" and (r["file"].startswith("cj1e-")
                or re.search(r"architect-bench-gpu-20260814/[^/]+/result\.json$", r["file"]))
                and "recapture" not in r["file"]])
    json.dump(dict(per_model_verdict=per_model, q38_27b_full_suites_only=core, task="MEQ-GDN-SSMDT-BIAS-PROBE-1", stage=0, verdict=verdict,
                   verdict_basis=dict(n=cover, union_rate=rates, set="all/eval_only"),
                   caveats=["union_rate is a lower bound where n_with_text < n (looping not assessable)",
                            "suite_counts rows carry length-cap counts only",
                            "model attribution is from record/meta/path tags; untagged rows are excluded"],
                   summary=summary, per_file=per_file,
                   no_item_trace_receipts={k: [dict(model=m, file=f) for m, f in v] for k, v in no_item.items()},
                   skipped=dict(skipped)), open(OUT, "w"), indent=1)

    print(verdict, per_model, core, cover, rates, dict(skipped))
    for k, d in summary.items():
        print(k, {m: (v.get("n"), v.get("truncated"), v.get("looping"), v.get("union"), v.get("union_rate"),
                      v.get("n_with_text"), v["files"]) for m, v in d.items() if v.get("n")})
    for r in per_file:
        if r["model"] in PRIMARY:
            print(r["scope"][:3], r["model"], r["file"][-90:], r["n"], r["truncated"], r["looping"], r["n_with_text"], r["stress_run"])
    print({k: len(v) for k, v in no_item.items()})


if __name__ == "__main__":
    main()
