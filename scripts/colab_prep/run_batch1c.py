#!/usr/bin/env python3
"""Batch 1C Colab runner: TD-ORDER-AUDIT-AND-REV-BENCH-1 HF arms + GPU-PLT-1 screen.

stdlib-only at import; torch/transformers/datasets imported lazily.
Usage: python run_batch1c.py --job {td_rev,loopcoder,all} --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TD16_SHA256 = "937c4ff28332e7541c92aa62d5ab7b7100c4b4c322cb2524141e807889e0f315"
TD17_SHA256 = "763949cdf07f422cbb3c4bd040392944034ae4caf23a07de08fcef04cfd1eb33"
TD16_DEFAULT = "td16-lookalikes.jsonl"
TD17_DEFAULT = "val.jsonl"  # tests/fixtures/typed_decisions/jev_ood_calibration/val.jsonl

REV_ARMS = [
    {"name": "Rev-gen1-mini", "repo": "delip/Rev-gen1-mini", "rev": "66cb9dc753b9c39d2638080cbaf02db8b8f18b41", "arm": "rev"},
    {"name": "Rev-gen1-nano", "repo": "delip/Rev-gen1-nano", "rev": "00ea61f5152600273a0328ff887e6ea144cbad5d", "arm": "rev"},
]
# shamazharikh/qwen-rlcd is a GitHub repo (state-forking inference code), not a HF model.
QWEN_RLCD_GITHUB = "shamazharikh/qwen-rlcd"
QWEN_RLCD_HF_LOOKUP = "https://huggingface.co/api/models/shamazharikh/qwen-rlcd"
NEG_CONTROL = {"name": "Qwen3-0.6B-causal-negctl", "repo": "Qwen/Qwen3-0.6B", "rev": None,
               "arm": "negative_control_causal"}

LOOPCODER = {"repo": "Multilingual-Multimodal-NLP/LoopCoder-V2", "rev": "b87cf3aa2186937b0d0362a684d7d30f234543e3",
             "transformers_pin": "transformers==4.57.1"}
HE_PLUS_MIN, LCB_PAPER, LCB_TOL = 80.0, 35.4, 5.0
LCB_MIN_N, BCB_MIN_N, HE_N = 200, 100, 164


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------- metrics
def compute_ece(confs: list[float], correct: list[int], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    n, ece = len(confs), 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if idx:
            ece += len(idx) / n * abs(sum(correct[i] for i in idx) / len(idx)
                                      - sum(confs[i] for i in idx) / len(idx))
    return round(ece, 6)


def auroc(scores: list[float], labels: list[int]) -> float | None:
    """P(score_pos > score_neg), ties 0.5. None when one class is absent."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    w = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return round(w / (len(pos) * len(neg)), 6)


def abstention_f1(confs: list[float], correct: list[int], tau: float = 0.6) -> float:
    """F1 of 'abstain' (conf<tau) as a detector of wrong answers."""
    tp = sum(1 for c, k in zip(confs, correct) if c < tau and not k)
    fp = sum(1 for c, k in zip(confs, correct) if c < tau and k)
    fn = sum(1 for c, k in zip(confs, correct) if c >= tau and not k)
    return round(2 * tp / (2 * tp + fp + fn), 6) if (2 * tp + fp + fn) else 0.0


def flip_rate(fwd: list[str], rev: list[str]) -> float:
    return round(sum(a != b for a, b in zip(fwd, rev)) / len(fwd), 6) if fwd else 0.0


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))], 2)


# ---------------------------------------------------------------- G5 scoring
def build_option_prompt(state: Any, question: str, label: str, desc: str) -> str:
    """ONE option per prompt (erratum G5): no sibling option text may appear."""
    st = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
    return (f"Context:\n{st}\n\nQuestion: {question}\n\nCandidate answer: {label}\n"
            f"Meaning: {desc}\n\nIs this candidate answer correct? Answer Yes or No.\nAnswer:")


def score_options_separately(scorer: Callable[[str], float], state: Any, question: str,
                             options: list[tuple[str, str]]) -> dict[str, float]:
    """scorer(prompt)->log-odds(yes vs no). One independent call per option."""
    return {lbl: float(scorer(build_option_prompt(state, question, lbl, d))) for lbl, d in options}


def normalize(scores: dict[str, float]) -> dict[str, float]:
    m = max(scores.values())
    e = {k: math.exp(v - m) for k, v in scores.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}


def audit_item(scorer: Callable[[str], float], state: Any, question: str,
               options: list[tuple[str, str]], gold: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    fwd = score_options_separately(scorer, state, question, options)
    lat_f = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    rev = score_options_separately(scorer, state, question, list(reversed(options)))
    lat_r = (time.perf_counter() - t1) * 1000
    pf, pr = normalize(fwd), normalize(rev)
    vf, vr = max(pf, key=pf.get), max(pr, key=pr.get)
    return {"pred_fwd": vf, "pred_rev": vr, "conf_fwd": pf[vf], "gold": gold,
            "correct": int(vf == gold), "tvd": 0.5 * sum(abs(pf[k] - pr[k]) for k in pf),
            "lat_ms": [lat_f, lat_r], "n_prompts": 2 * len(options)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    confs = [r["conf_fwd"] for r in rows]
    corr = [r["correct"] for r in rows]
    lat = [x for r in rows for x in r["lat_ms"]]
    n = len(rows)
    return {"n": n, "accuracy": round(sum(corr) / n, 4) if n else 0.0,
            "order_flip_rate": flip_rate([r["pred_fwd"] for r in rows], [r["pred_rev"] for r in rows]),
            "mean_tvd_fwd_vs_rev": round(statistics.mean(r["tvd"] for r in rows), 6) if n else 0.0,
            "abstention_f1": abstention_f1(confs, corr), "ece": compute_ece(confs, corr),
            "auroc": auroc(confs, corr),
            "latency_ms": {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)},
            "scoring_mode": "separate_option_independent_forward_pass"}


# ---------------------------------------------------------------- suites
def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def td16_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        c = r["check"]
        out.append({"state": r["context"], "question": str(c["question"]),
                    "options": [("yes", str(c["yes_if"])), ("no", str(c["no_if"]))],
                    "gold": "yes" if int(r["label"]) == 1 else "no"})
    return out


def td17_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"state": r["state"], "question": str(r["question"]),
             "options": [(k, str(v)) for k, v in r["options"].items()], "gold": str(r["label"])}
            for r in rows if r.get("type") == "choice"]


def verify_fixture(path: Path, sha: str) -> dict[str, Any]:
    got = sha256_file(path)
    if got != sha:
        raise SystemExit(f"fixture SHA mismatch {path}: {got} != {sha}")
    return {"path": str(path), "sha256": got}


def qwen_rlcd_receipt() -> dict[str, Any]:
    rec: dict[str, Any] = {"github": QWEN_RLCD_GITHUB, "hf_lookup_url": QWEN_RLCD_HF_LOOKUP,
                           "checked_at": now()}
    try:
        with urllib.request.urlopen(QWEN_RLCD_HF_LOOKUP, timeout=15) as r:
            rec["http_status"] = r.status
    except urllib.error.HTTPError as e:
        rec["http_status"] = e.code
    except Exception as e:  # noqa: BLE001
        rec["http_status"] = None
        rec["error"] = repr(e)
    rec["resolved_hf_model"] = None if rec.get("http_status") != 200 else QWEN_RLCD_GITHUB
    rec["fallback"] = None if rec["resolved_hf_model"] else NEG_CONTROL["repo"]
    rec["note"] = ("qwen-rlcd is a GitHub state-forking inference repo over Qwen3.5-0.8B; no public HF "
                   "model. Causal-only Qwen3-0.6B (one option per prompt, no shared state) is the "
                   "documented negative control.")
    return rec


def make_hf_scorer(repo: str, rev: str | None) -> Callable[[str], float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in (" Yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in (" No", "No")]

    @torch.no_grad()
    def scorer(prompt: str) -> float:
        ids = tok(prompt, return_tensors="pt").to(dev)  # fresh forward, no cache reuse
        lp = torch.log_softmax(model(**ids, use_cache=False).logits[0, -1].float(), -1)
        return float(torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0))
    return scorer


def run_td_rev(a: argparse.Namespace, out: Path) -> dict[str, Any]:
    fx = {"td16": verify_fixture(Path(a.td16), TD16_SHA256), "td17": verify_fixture(Path(a.td17), TD17_SHA256)}
    suites = {"td16_k2": td16_items(load_jsonl(Path(a.td16))), "td17_k4": td17_items(load_jsonl(Path(a.td17)))}
    receipt: dict[str, Any] = {"task_id": "TD-ORDER-AUDIT-AND-REV-BENCH-1", "created_at": now(),
                               "erratum": "G5_separate_option_scoring", "fixtures": fx,
                               "qwen_rlcd_resolution": qwen_rlcd_receipt(), "arms": {}}
    ck = out / "td_rev_checkpoint.json"
    if ck.exists():
        receipt["arms"] = json.loads(ck.read_text())
    for arm in REV_ARMS + [NEG_CONTROL]:
        if arm["name"] in receipt["arms"]:
            continue
        try:
            scorer = make_hf_scorer(arm["repo"], arm["rev"])
            res = {"repo": arm["repo"], "revision": arm["rev"], "role": arm["arm"], "suites": {}}
            for sname, items in suites.items():
                rows = [audit_item(scorer, it["state"], it["question"], it["options"], it["gold"])
                        for it in items]
                res["suites"][sname] = summarize(rows)
        except Exception as e:  # noqa: BLE001
            res = {"repo": arm["repo"], "status": "ERROR", "error": repr(e)}
        receipt["arms"][arm["name"]] = res
        ck.write_text(json.dumps(receipt["arms"], indent=1))
    (out / "td_order_audit_rev_receipt.json").write_text(json.dumps(receipt, indent=1))
    return receipt


# ---------------------------------------------------------------- GPU-PLT-1
def gpu_plt1_verdict(he_plus: float | None, lcb: float | None, lcb_n: int,
                     bcb_n: int = 0, he_n: int = HE_N) -> dict[str, Any]:
    """Fail-closed: missing/undersized inputs => NO-GO."""
    reasons = []
    if he_plus is None or he_n != HE_N:
        reasons.append("HE+ missing or n!=164")
    elif he_plus < HE_PLUS_MIN:
        reasons.append(f"HE+ {he_plus} < {HE_PLUS_MIN}")
    if lcb is None or lcb_n < LCB_MIN_N:
        reasons.append(f"LCB missing or n={lcb_n}<{LCB_MIN_N}")
    elif abs(lcb - LCB_PAPER) > LCB_TOL:
        reasons.append(f"LCB {lcb} not within {LCB_TOL} of {LCB_PAPER}")
    if bcb_n < BCB_MIN_N:
        reasons.append(f"BCB-hard n={bcb_n}<{BCB_MIN_N}")
    return {"verdict": "NO-GO" if reasons else "STAGE1_PASS", "reasons": reasons}


def ensure_loopcoder_python(a: argparse.Namespace, out: Path) -> str:
    if a.loopcoder_python:
        return a.loopcoder_python
    venv = out / "venv_tf4571"
    py = venv / "bin" / "python"
    if not py.exists():
        subprocess.check_call([sys.executable, "-m", "venv", str(venv)])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", LOOPCODER["transformers_pin"],
                               "torch", "accelerate", "datasets", "evalplus"])
    return str(py)


def run_loopcoder(a: argparse.Namespace, out: Path) -> dict[str, Any]:
    py = ensure_loopcoder_python(a, out)
    wk = out / "loopcoder_worker_result.json"
    if not wk.exists():  # checkpoint: worker is resumable via its own per-task files
        subprocess.check_call([py, str(Path(__file__).resolve()), "--loopcoder-worker", "--out", str(out),
                               "--lcb-cutoff", a.lcb_cutoff, "--lcb-dir", a.lcb_dir or ""])
    w = json.loads(wk.read_text())
    v = gpu_plt1_verdict(w.get("he_plus"), w.get("lcb"), w.get("lcb_n", 0), w.get("bcb_n", 0),
                         w.get("he_n", 0))
    receipt = {"task_id": "GPU-PLT-1", "created_at": now(), "model": LOOPCODER, "worker": w,
               "gates": {"he_plus_min": HE_PLUS_MIN, "lcb_paper": LCB_PAPER, "lcb_tol": LCB_TOL,
                         "lcb_min_n": LCB_MIN_N, "bcb_min_n": BCB_MIN_N}, **v}
    (out / "gpu_plt1_receipt.json").write_text(json.dumps(receipt, indent=1))
    return receipt


def sandbox_run(code: str, stdin: str = "", timeout: int = 10) -> tuple[bool, str]:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.py"
        f.write_text(code)
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], input=stdin, capture_output=True,
                               text=True, timeout=timeout, cwd=d, check=False)
            return p.returncode == 0, p.stdout
        except subprocess.TimeoutExpired:
            return False, "timeout"


def loopcoder_worker(a: argparse.Namespace, out: Path) -> None:  # runs inside the pinned venv
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("torch.version.hip", getattr(torch.version, "hip", None), "bf16",
          torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    tok = AutoTokenizer.from_pretrained(LOOPCODER["repo"], revision=LOOPCODER["rev"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(LOOPCODER["repo"], revision=LOOPCODER["rev"],
                                                 torch_dtype=torch.bfloat16, trust_remote_code=True,
                                                 device_map="auto").eval()

    def gen(prompt: str) -> str:
        ids = tok(prompt, return_tensors="pt").to(model.device)
        o = model.generate(**ids, max_new_tokens=1024, do_sample=False)
        return tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def strip(t: str) -> str:
        return t.split("```python")[1].split("```")[0] if "```python" in t else t.replace("```", "")

    res: dict[str, Any] = {"model_rev": LOOPCODER["rev"]}
    from evalplus.data import get_human_eval_plus
    probs = get_human_eval_plus()
    sf = out / "he_samples.jsonl"
    done = {json.loads(x)["task_id"] for x in sf.read_text().splitlines()} if sf.exists() else set()
    with sf.open("a") as f:
        for tid, p in probs.items():
            if tid not in done:
                f.write(json.dumps({"task_id": tid, "solution": p["prompt"] + "\n" + strip(gen(p["prompt"]))}) + "\n")
                f.flush()
    subprocess.call([sys.executable, "-m", "evalplus.evaluate", "--dataset", "humaneval", "--samples", str(sf)])
    er = sf.with_name(sf.stem + "_eval_results.json")
    if er.exists():
        ev = json.loads(er.read_text())["eval"]
        ok = sum(1 for v in ev.values() if v[0]["base_status"] == "pass" and v[0]["plus_status"] == "pass")
        res.update(he_plus=round(100 * ok / len(ev), 2), he_n=len(ev))
    # LCB: post-cutoff stdin problems; local dir wins over HF
    if a.lcb_dir and Path(a.lcb_dir).exists():
        rows = [r for p in sorted(Path(a.lcb_dir).glob("*.jsonl")) for r in load_jsonl(p)]
        res["lcb_source"] = a.lcb_dir
    else:
        rows = list(load_dataset("livecodebench/code_generation_lite", split="test", trust_remote_code=True))
        res["lcb_source"] = "hf:livecodebench/code_generation_lite"
    rows = [r for r in rows if str(r.get("contest_date", ""))[:10] > a.lcb_cutoff]
    ok = 0
    for r in rows:
        code = strip(gen(r["question_content"] + "\nRead stdin, write stdout. Python code only."))
        tests = json.loads(r["public_test_cases"]) if isinstance(r["public_test_cases"], str) else r["public_test_cases"]
        ok += int(all(sandbox_run(code, t["input"])[0] and sandbox_run(code, t["input"])[1].strip() == t["output"].strip()
                      for t in tests))
    res.update(lcb=round(100 * ok / len(rows), 2) if rows else None, lcb_n=len(rows))
    bcb = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    res.update(bcb_dataset="bigcode/bigcodebench-hard", bcb_n=len(bcb), bcb_pass_at_1=None,
               bcb_note="count/SHA recorded; execution needs bigcodebench deps (run `bigcodebench.evaluate`)")
    (out / "loopcoder_worker_result.json").write_text(json.dumps(res, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=["td_rev", "loopcoder", "all"], default="all")
    ap.add_argument("--out", default="batch1c_out")
    ap.add_argument("--td16", default=TD16_DEFAULT)
    ap.add_argument("--td17", default=TD17_DEFAULT)
    ap.add_argument("--loopcoder-python", default=None)
    ap.add_argument("--loopcoder-worker", action="store_true")
    ap.add_argument("--lcb-cutoff", default="2025-01-01")
    ap.add_argument("--lcb-dir", default="/mnt/raid0/llm/datasets/livecodebench_v5_v6/")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.loopcoder_worker:
        loopcoder_worker(a, out)
        return 0
    if a.job in ("td_rev", "all"):
        run_td_rev(a, out)
    if a.job in ("loopcoder", "all"):
        run_loopcoder(a, out)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
