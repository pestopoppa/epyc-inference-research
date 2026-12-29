#!/usr/bin/env python3
"""Parity check: mobius-eval (llama.cpp) vs PyTorch FP32 refs. Exit 0 iff max_abs_prob_diff<=1e-3 and all argmax match.
ASSUMED mobius-eval contract (its source is an empty stub at writing time; adjust run_one if it differs):
  mobius-eval -m MODEL [--lora L] -t N --tokens 1,2,3 -> stdout contains a JSON object {"logits":[255 floats]}
  (last-token readout logits, full bidirectional attention over all tokens). Fixture set = lora_v5 if --lora else base (full_bidir)."""
import argparse, json, math, subprocess, sys

def softmax(z):
    m = max(z); e = [math.exp(x - m) for x in z]; s = sum(e); return [x / s for x in e]

def run_one(a, toks):
    cmd = [a.mobius_eval, "-m", a.model, "-t", str(a.threads), "--tokens", ",".join(map(str, toks))]
    if a.lora: cmd += ["--lora", a.lora]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
    if r.returncode: raise RuntimeError(f"rc={r.returncode}: {r.stderr[-400:]}")
    out = r.stdout; i = out.find("{")
    return json.loads(out[i:out.rindex("}") + 1])["logits"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mobius-eval", required=True); p.add_argument("--model", required=True); p.add_argument("--lora")
    p.add_argument("--refs", default="/mnt/raid0/llm/tmp/mobius_pt_fp32_refs.json"); p.add_argument("--threads", type=int, default=16)
    p.add_argument("--timeout", type=int, default=600); p.add_argument("--out", required=True)
    p.add_argument("--prob-tol", type=float, default=1e-3)
    a = p.parse_args()
    refs = json.load(open(a.refs))["fixtures"]; tag = "lora_v5" if a.lora else "base"
    rows, errs = [], 0
    for f in refs:
        try:
            lg = run_one(a, f["tokens"])
        except Exception as e:
            rows.append({"prompt_id": f["prompt_id"], "error": str(e)}); errs += 1; continue
        idx, t = f["answer_code_indices"], f["temperature"]
        rl, rp = f[f"{tag}_logits_full_bidir"], f[f"{tag}_probs_full_bidir"]
        gp = softmax([lg[i] / t for i in idx])
        rows.append({"prompt_id": f["prompt_id"],
                     "max_abs_logit_diff": max(abs(lg[i] - rl[i]) for i in idx),
                     "max_abs_prob_diff": max(abs(x - y) for x, y in zip(gp, [rp[i] for i in range(len(idx))])),
                     "argmax_match": max(range(len(idx)), key=lambda i: gp[i]) == max(range(len(idx)), key=lambda i: rp[i])})
    ok_rows = [r for r in rows if "error" not in r]
    s = {"fixture_set": tag, "n": len(refs), "errors": errs,
         "max_abs_logit_diff": max((r["max_abs_logit_diff"] for r in ok_rows), default=None),
         "max_abs_prob_diff": max((r["max_abs_prob_diff"] for r in ok_rows), default=None),
         "argmax_match": f"{sum(r['argmax_match'] for r in ok_rows)}/{len(refs)}"}
    s["pass"] = errs == 0 and s["max_abs_prob_diff"] <= a.prob_tol and s["argmax_match"] == f"{len(refs)}/{len(refs)}"
    json.dump({"summary": s, "fixtures": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(s)); sys.exit(0 if s["pass"] else 1)

if __name__ == "__main__":
    main()
