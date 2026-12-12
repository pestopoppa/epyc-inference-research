#!/usr/bin/env python3
"""Offline local G6 eval driver for Tsuki GGUF arms (MI210 / ZEN5). No server, no network.

Builds exact llama-perplexity (full-vocab KLD vs the pinned baseline) and llama-completion
(paired D3 held-out tasks + paired ABBA decode/prefill timing) argv arrays. Nothing executes on
import or with --dry-run; tests inject ``runner``. Emits a G6 receipt; ``combine_g6`` folds MI210 +
ZEN5 receipts (and optional Colab G1-G5 evidence) into evidence for evaluate_opsd_gates().
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import colab_tsuki_qwen4_smoke as ts  # noqa: E402
import tsuki_colab_capture as cap  # noqa: E402

DEFAULT_LLAMA = "/mnt/raid0/llm/llama.cpp-experimental"
DEVICES = ("MI210", "ZEN5")
TIMING_PROMPT = "Explain, step by step, how to compute the greatest common divisor of 1071 and 462."
KLD_RE = re.compile(r"Mean\s+KLD:\s*([-+0-9.eE]+)")
PREFILL_RE = re.compile(r"prompt eval time\s*=.*?([0-9.]+)\s+tokens per second")
DECODE_RE = re.compile(r"(?<!prompt )eval time\s*=.*?([0-9.]+)\s+tokens per second")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="candidate GGUF (served quant)")
    p.add_argument("--baseline", required=True, help="pinned reference GGUF")
    p.add_argument("--task-manifest", default=str(cap.DEFAULT_TASK_MANIFEST))
    p.add_argument("--device", required=True, choices=DEVICES)
    p.add_argument("--output", required=True)
    p.add_argument("--llama-dir", default=DEFAULT_LLAMA)
    p.add_argument("--heldout-file", default=None, help="KLD text; default: D3 prompts from the manifest")
    p.add_argument("--abba-cycles", type=int, default=3)
    p.add_argument("--aa-floor", type=float, default=0.002)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-gpu-layers", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.abba_cycles < 3 or not 0 < a.aa_floor:
        p.error("--abba-cycles >= 3 and --aa-floor > 0 required")
    if a.n_gpu_layers is None:
        a.n_gpu_layers = 99 if a.device == "MI210" else 0
    return a


def _common(a):
    out = ["-ngl", str(a.n_gpu_layers)]
    return out + (["-t", str(a.threads)] if a.threads else [])


def completion_argv(a, model, prompt, n_predict):
    return [str(Path(a.llama_dir) / "build/bin/llama-completion"), "-m", str(model), "-p", prompt,
            "-n", str(n_predict), "--temp", "0", "--seed", str(a.seed), "-c", "4096",
            "--no-display-prompt", "-no-cnv", *_common(a)]


def build_commands(a, manifest):
    """Pure argv construction (no I/O beyond path arithmetic)."""
    out = Path(a.output)
    work = out.with_name(out.name + ".work")
    heldout = Path(a.heldout_file) if a.heldout_file else work / "d3_heldout.txt"
    logits = work / "baseline.kld.logits"
    ppl = str(Path(a.llama_dir) / "build/bin/llama-perplexity")
    kld_common = ["-f", str(heldout), "-c", "4096", *_common(a)]
    n_new = a.max_new_tokens or manifest["eval"]["max_new_tokens"]
    tasks = [{"id": r["id"], "answer": r["answer"],
              "baseline": completion_argv(a, a.baseline, cap.user_text(r["prompt"]), n_new),
              "candidate": completion_argv(a, a.model, cap.user_text(r["prompt"]), n_new)}
             for r in manifest["splits"]["heldout"]]
    abba = []
    for cycle in range(a.abba_cycles):
        for arm in ("A", "B", "B", "A"):
            abba.append({"cycle": cycle, "arm": arm,
                         "argv": completion_argv(a, a.baseline if arm == "A" else a.model, TIMING_PROMPT, 128)})
    env = {"HIP_VISIBLE_DEVICES": "-1"} if a.device == "ZEN5" else {}
    return {"device": a.device, "env": env, "heldout_file": str(heldout), "work_dir": str(work),
            "kld": [[ppl, "-m", str(a.baseline), *kld_common, "--save-all-logits", str(logits)],
                    [ppl, "-m", str(a.model), *kld_common, "--kl-divergence-base", str(logits),
                     "--kl-divergence"]],
            "tasks": tasks, "abba": abba}


def _sha(path):
    p = Path(path)
    return cc.sha256_file(p) if p.is_file() else None


def _served_quant(path):
    try:
        return int(cc.read_gguf_metadata(path).get("general.file_type", -1)) == 15  # MOSTLY_Q4_K_M
    except Exception:  # noqa: BLE001 - absent/foreign file: fall back to the arm filename contract
        return "Q4_K_M" in Path(path).name


def default_runner(env):
    def run(argv):
        proc = subprocess.run(argv, capture_output=True, text=True, env={**os.environ, **env}, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    return run


def _checked(runner, argv):
    code, stdout, stderr = runner(argv)
    if code != 0:
        raise RuntimeError(f"command failed ({code}): {argv[0]}: {stderr[-400:]}")
    return stdout, stderr


def evaluate(a, manifest, runner):
    plan = build_commands(a, manifest)
    heldout = Path(plan["heldout_file"])
    if not a.heldout_file:
        cc.write_atomic(heldout, "\n\n".join(r["prompt"] for r in manifest["splits"]["heldout"]).encode())
    _checked(runner, plan["kld"][0])
    out, err = _checked(runner, plan["kld"][1])
    m = KLD_RE.search(out + err)
    if not m:
        raise RuntimeError("llama-perplexity printed no Mean KLD (full-vocab KLD missing)")
    kld = float(m.group(1))
    base_ok, cand_ok, rows = [], [], []
    for t in plan["tasks"]:
        b_text, _ = _checked(runner, t["baseline"])
        c_text, _ = _checked(runner, t["candidate"])
        b, c = cap.answer_correct(b_text, t["answer"]), cap.answer_correct(c_text, t["answer"])
        base_ok.append(b)
        cand_ok.append(c)
        rows.append({"id": t["id"], "baseline_correct": b, "candidate_correct": c})
    gain, lo, hi = cap.paired_bootstrap_ci(base_ok, cand_ok, seed=a.seed, n=manifest["eval"]["bootstrap"])
    timing = {"A": {"decode": [], "prefill": []}, "B": {"decode": [], "prefill": []}}
    cycles = {}
    for item in plan["abba"]:
        out, err = _checked(runner, item["argv"])
        text = out + "\n" + err
        dec, pre = DECODE_RE.findall(text), PREFILL_RE.findall(text)
        if not dec or not pre:
            raise RuntimeError("llama-completion printed no perf timings")
        timing[item["arm"]]["decode"].append(float(dec[-1]))
        timing[item["arm"]]["prefill"].append(float(pre[-1]))
        cycles.setdefault(item["cycle"], {"A": [], "B": []})[item["arm"]].append(float(dec[-1]))
    mean = cap._mean
    cycle_ratios = [mean(v["B"]) / mean(v["A"]) for _, v in sorted(cycles.items())]
    decode_ratio = mean(timing["B"]["decode"]) / mean(timing["A"]["decode"])
    prefill_ratio = mean(timing["B"]["prefill"]) / mean(timing["A"]["prefill"])
    local = {"device": a.device, "full_vocab": True, "served_quant": _served_quant(a.model),
             "kld_mean": kld, "aa_floor": a.aa_floor, "inside_aa_band": 0 <= kld <= min(0.005, a.aa_floor),
             "abba_cycles": len(cycles), "abba_cycle_decode_ratios": cycle_ratios,
             "decode_ratio": decode_ratio, "prefill_ratio": prefill_ratio,
             "decode_tok_s": mean(timing["B"]["decode"]), "prefill_tok_s": mean(timing["B"]["prefill"])}
    d3 = {"seed": a.seed, "device": a.device, "tasks": len(rows), "paired": True,
          "baseline_accuracy": mean([float(x) for x in base_ok]),
          "candidate_accuracy": mean([float(x) for x in cand_ok]),
          "gain_pp": 100 * gain, "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi}
    return plan, local, d3, rows


def provenance(a):
    bins = {n: _sha(Path(a.llama_dir) / "build/bin" / n) for n in ("llama-perplexity", "llama-completion")}
    return {"binary_sha256": bins, "model_sha256": _sha(a.model), "baseline_sha256": _sha(a.baseline),
            "task_manifest_sha256": _sha(a.task_manifest), "llama_dir": str(a.llama_dir)}


def combine_g6(receipts, colab_evidence=None):
    """Fold per-device/per-seed receipts into evidence; worst KLD per device is kept."""
    local, d3 = {}, []
    for r in receipts:
        row = r["G6"]["local_receipts"][0]
        if row["device"] not in local or row["kld_mean"] > local[row["device"]]["kld_mean"]:
            local[row["device"]] = row
        d3.extend(r["G6"]["heldout_confirmations"])
    evidence = dict(colab_evidence or {})
    evidence["G6"] = {"local_receipts": [local[d] for d in sorted(local)], "heldout_confirmations": d3}
    return evidence, ts.evaluate_opsd_gates(evidence)


def main(argv=None, runner=None):
    a = parse_args(argv)
    manifest = cap.load_task_manifest(a.task_manifest)
    if a.dry_run:
        plan = build_commands(a, manifest)
        print(json.dumps({"dry_run": True, **plan, "tasks": len(plan["tasks"]),
                          "task_argv_example": plan["tasks"][0]}, indent=2))
        return 0
    plan, local, d3, rows = evaluate(a, manifest, runner or default_runner(build_commands(a, manifest)["env"]))
    receipt = {"schema_version": 1, "package": ts.PACKAGE, "device": a.device, "seed": a.seed,
               "argv": {"kld": plan["kld"], "abba": [i["argv"] for i in plan["abba"]]},
               "provenance": provenance(a), "d3_rows": rows,
               "G6": {"local_receipts": [local], "heldout_confirmations": [d3]}}
    receipt["verdict"] = ("PASS" if local["inside_aa_band"] and local["served_quant"]
                          and d3["tasks"] >= 150 and d3["gain_pp"] >= 10 and d3["ci_low_pp"] >= 5 else "FAIL")
    cc.write_atomic(Path(a.output), json.dumps(receipt, indent=2, allow_nan=False).encode())
    print(json.dumps({"output": a.output, "verdict": receipt["verdict"], **local, **d3}, indent=2))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
