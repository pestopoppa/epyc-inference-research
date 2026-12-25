"""Run from this directory under nice -n 19 taskset -c 8-15 python3."""

import json
import os
import re
import subprocess as sp
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path("/mnt/raid0/llm/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF")
BIN = Path("build_hip/bin")
GPU = ["taskset", "-c", "0-3"]
CPU = ["nice", "-n", "19", "taskset", "-c", "8-15"]
ENV = dict(os.environ, HIP_VISIBLE_DEVICES="0")
MODES = ["per_loop", "last_loop"]
QUANTS = ["BF16", "Q8_0", "Q4_K_M"]
RUN = Path("runs")
RUN.mkdir(exist_ok=True)


def model(q):
    return ROOT / f"NVIDIA-Nemotron-Labs-Dory2.0-4B-{q}.gguf"


def overrides(k, m):
    return [
        "--override-kv",
        f"dory2.num_loops=int:{k}",
        "--override-kv",
        "dory2.recurrent_kv_cache_mode=str:" + m,
    ]


def thermal(data):
    d = data["card1"]
    return {
        "t": time.time(),
        "hbm": max(
            float(v) for key, v in d.items() if "HBM" in key or "memory)" in key
        ),
        "sclk": int(re.search(r"\d+", d["sclk clock speed:"])[0]),
        "vram": int(d["VRAM Total Used Memory (B)"]),
    }


def gate():
    row = thermal(json.loads(Path("gate.tmp").read_text()))
    row["pass"] = row["hbm"] <= 62 and row["sclk"] == 1700
    with open(os.environ["DORY_GATE"], "a") as f:
        print(json.dumps(row), file=f)
    sys.exit(int(not row["pass"]))


def bench():
    for q, k, m in product(QUANTS, range(1, 5), MODES):
        base = RUN / f"{q}-{k}-{m}"
        out = base.with_suffix(".json")
        if out.exists():
            continue
        gates = base.with_suffix(".gate")
        gates.write_text("")
        cmd = GPU + [
            BIN / "llama-bench",
            "-m",
            model(q),
            "-ngl",
            "99",
            "-p",
            "512",
            "-n",
            "128",
            "-r",
            "3",
            "-t",
            "4",
            "-o",
            "json",
            *overrides(k, m),
        ]
        print(base, flush=True)
        samples = []
        with base.with_suffix(".log").open("w") as err:
            p = sp.Popen(
                cmd, env=dict(ENV, DORY_GATE=str(gates)), stdout=sp.PIPE, stderr=err
            )
            while p.poll() is None:
                samples.append(
                    thermal(
                        json.loads(
                            sp.check_output(
                                GPU
                                + [
                                    "rocm-smi",
                                    "-d",
                                    "1",
                                    "--showtemp",
                                    "--showclocks",
                                    "--showmeminfo",
                                    "vram",
                                    "--json",
                                ],
                                env=ENV,
                            )
                        )
                    )
                )
                time.sleep(0.45)
            if p.returncode:
                raise RuntimeError((base, p.returncode))
            rows = json.loads(p.stdout.read())
        checks = list(map(json.loads, gates.read_text().splitlines()))
        assert sum(r["pass"] for r in checks) == 2
        out.write_text(
            json.dumps(
                {
                    "q": q,
                    "k": k,
                    "mode": m,
                    "results": rows,
                    "gates": checks,
                    "thermal": samples,
                    "peak_vram_bytes": max(r["vram"] for r in samples + checks),
                }
            )
        )


SMOKE = {"text": "The capital of France is", "limit": 12}
ITEMS = [
    ("37 + 58", 95),
    ("What is 23 times 17?", 391),
    ("What is 15% of 260?", 39),
    ("Solve for x: 7*x - 9 = 54.", 9),
    ("If 2*(x+3)=28, find x.", 11),
    ("How many unordered pairs can be chosen from 9 students?", 36),
    ("How many distinct permutations of BANANA are there?", 60),
    ("How many three-bit strings have exactly two ones?", 3),
    ("What does Python print? print(sum(range(2, 12, 3)))", 26),
    ("What does Python print? print(17 // 3 + 17 % 3)", 7),
    ('What does Python print? print(len(set("abracadabra")))', 5),
    (
        "A is older than B by 7 years. B is twice as old as C, who is 9. How old is A?",
        25,
    ),
]


def prompt(q):
    return (
        "<|im_start|>user\n"
        + q
        + " Show a short calculation, then end with Answer: followed by the integer.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def probe(q, k, m, requests, tag, cpu=False):
    base = RUN / f"{tag}-{q}-{k}-{m}"
    f = base.with_suffix(".json")
    if not f.exists():
        cmd = (CPU if cpu else GPU) + ["./probe", model(q), *overrides(k, m)]
        if cpu:
            cmd += ["--device", "none"]
        print(base, flush=True)
        with base.with_suffix(".log").open("w") as err:
            result = sp.check_output(
                cmd,
                input="".join(json.dumps(r) + "\n" for r in requests),
                text=True,
                stderr=err,
                env=ENV if cpu else dict(ENV, DORY_GATE=str(base.with_suffix(".gate"))),
            )
        rows = [json.loads(line) for line in result.splitlines()]
        assert len(rows) == len(requests)
        f.write_text(json.dumps(rows))
    return json.loads(f.read_text())


def cpu_run():
    for k in (1, 4):
        probe("BF16", k, "per_loop", [SMOKE], "cpu", True)


PARITY_TEXT = "A train travels 60 miles in 2 hours. Its speed is 30 miles per hour."


def control():
    for k, m in product(range(1, 5), MODES):
        probe(
            "BF16",
            k,
            m,
            [{"text": PARITY_TEXT, "parity": True, "control": True}],
            "control",
        )


def gpu_run():
    for q in QUANTS[:2]:
        for k, m in [
            (4, "per_loop"),
            (1, "per_loop"),
            (2, "per_loop"),
            (3, "per_loop"),
        ] + [(i, "last_loop") for i in range(4, 0, -1)]:
            if q == "Q8_0" and m == "last_loop" and k != 4:
                continue
            req = [SMOKE]
            if q == "BF16":
                req.append(
                    {
                        "text": PARITY_TEXT,
                        "parity": True,
                    }
                )
            if m == "per_loop" or k == 4:
                req.extend(
                    {"text": direct(question), "limit": 64} for question, _ in ITEMS
                )
            if k == 1 and m == "per_loop":
                target = json.loads((RUN / f"gpu-{q}-4-per_loop.json").read_text())[
                    -len(ITEMS) :
                ]
                req.extend(
                    {"text": direct(question), "force": r["ids"]}
                    for (question, _), r in zip(ITEMS, target)
                )
            if k == 4 and m == "per_loop":
                req.insert(
                    len(req) - len(ITEMS),
                    {
                        "text": "The first five prime numbers in increasing order are 2, 3, 5, 7, 11.",
                        "verify": True,
                    },
                )
            probe(q, k, m, req, "gpu")


RECEIPT = Path("MODEL-DORY2-4B-LOOPED-EVAL-1-MI210.json")


@dataclass
class SelfSpecLoopController:
    """Position-only SandRunes plan. A verifier needs private tentative GDP and conv state."""

    base: int = 0
    length: int = 3
    pending: int = 0

    def draft(self, n):
        if self.pending or not 1 <= n <= self.length:
            raise ValueError("invalid draft")
        self.pending = n
        return self.watermarks()

    def watermarks(self):
        return {
            x: self.base + (self.pending if x in ("input", "scratch") else 0)
            for x in ("input", "scratch", "recurrent", "output", "gdp", "conv")
        }

    def rollback(self):
        self.pending = 0
        return self.watermarks()

    def verify(self, matched):
        if not self.pending or not 0 <= matched <= self.pending:
            raise ValueError("invalid match")
        truncate = self.base + matched
        batch = self.pending + 1
        self.base = truncate + 1
        return {
            "truncate_input": truncate,
            "verify_tokens": batch,
            "committed": self.rollback(),
        }

    def adapt(self, rate):
        if not 0 <= rate <= 1:
            raise ValueError("invalid rate")
        self.length = max(1, min(8, self.length + int(rate > 0.85) - int(rate < 0.55)))


def grade(row, answer):
    # Require an unambiguous terminal integer, not a match in the reasoning.
    s = (
        row["output"]
        .strip()
        .replace("**", "")
        .replace("$", "")
        .replace("\\(", "")
        .replace("\\)", "")
    )
    s = re.sub(r"\\boxed\{(-?\d+)\}", r"\1", s)
    match = re.search(r"(?:^|[Aa]nswer\s*[:=]|\n)\s*(-?\d+)\s*\.?\s*$", s)
    return bool(row["eog"] and match and int(match[1]) == answer)


def score(q, k, m, rows):
    graded = [
        dict(**r, question=question, expected=answer, correct=grade(r, answer))
        for r, (question, answer) in zip(rows, ITEMS, strict=True)
    ]
    solved = sum(r["correct"] for r in graded)
    ms = sum(r["ms"] for r in graded)
    return {
        "q": q,
        "k": k,
        "mode": m,
        "items": graded,
        "accuracy": solved / len(graded),
        "solved": solved,
        "wall_ms": ms,
        "ms_per_solved": ms / solved if solved else None,
        "tokens": sum(len(r["ids"]) - int(r["eog"]) for r in graded),
        "capped": sum(not r["eog"] for r in graded),
    }


def summarize_parity(k, m, data):
    rows = data["rows"]
    return dict(
        k=k,
        mode=m,
        **data,
        bit_exact=all(not r["different"] for r in rows),
        top1_matches=sum(r["cached"] == r["full"] for r in rows),
        tie_safe=all(r["regret"] <= 1e-5 for r in rows),
        max_abs=max(r["max_abs"] for r in rows),
        mae=sum(r["mae"] for r in rows) / len(rows),
    )


def spec(q, benchmarks, targets, drafts, verify):
    def tg(k):
        return next(
            1000 / r["results"][1]["avg_ts"]
            for r in benchmarks
            if r["q"] == q and r["k"] == k and r["mode"] == "per_loop"
        )

    hits = [
        [a == b for a, b in zip(t["ids"], d["ids"], strict=True)]
        for t, d in zip(targets, drafts, strict=True)
    ]
    p = sum(map(sum, hits)) / sum(map(len, hits))
    # Greedy verification accepts through the first mismatch, including its correction.
    blocks = []
    for seq in hits:
        i = 0
        while i + 4 <= len(seq):
            n = next((j for j in range(3) if not seq[i + j]), 3)
            blocks.append(n)
            i += n + 1
    draft = tg(1)
    full = tg(4)
    batch = median(verify)
    committed = 1 + sum(blocks) / len(blocks) if blocks else None
    verify_share = 110 / 124
    cost = 3 * draft + batch * verify_share
    return {
        "q": q,
        "teacher_forced_top1": p,
        "positions": sum(map(len, hits)),
        "matches": sum(map(sum, hits)),
        "hits": hits,
        "blocks": blocks,
        "mean_committed": committed,
        "accepted_draft_fraction": sum(blocks) / (3 * len(blocks)) if blocks else None,
        "reject_block_fraction": sum(x < 3 for x in blocks) / len(blocks)
        if blocks
        else None,
        "layer_model_step_ms": full * (3 * 52 + 110) / 124,
        "rollback_budget_no_reuse_ms": committed * full - 3 * draft - batch
        if committed
        else None,
        "draft_ids": [d["ids"] for d in drafts],
        "iid_committed": sum(p**i for i in range(4)),
        "k1_ms": draft,
        "k4_ms": full,
        "verify4_ms_samples": verify,
        "verify4_ms": batch,
        "draft_layer_fraction": 52 / 124,
        "verify_layer_fraction": verify_share,
        "estimated_step_ms": cost,
        "break_even_committed": cost / full,
        "rollback_budget_ms": committed * full - cost if committed else None,
        "estimated_speedup": committed * full / cost if committed else None,
        "without_input_reuse_ms": 3 * draft + batch,
    }


def splits(path):
    s = re.search(
        r"sched_reserve: graph.*?splits = ([0-9 /]+),", Path(path).read_text(errors="replace")
    )[1]
    return [int(x) for x in s.split("/")]


def tbo(path):
    s = Path(path).read_text()
    rect = [x for x in s.splitlines() if "key_size=64" in x and "head_size=32," in x]
    ok, total = map(int, re.search(r"(\d+)/(\d+) tests passed", s).groups())
    return {
        "passed": ok,
        "total": total,
        "rect_pass": sum("OK" in x for x in rect),
        "rect_deferred": sum("kda=0" in x and "not supported" in x for x in rect),
        "kda_unsupported": sum("kda=1" in x and "not supported" in x for x in rect),
    }


def frontier(rows, fields):
    def dominates(a, b):
        return all(a[x] >= b[x] for x in fields) and any(a[x] > b[x] for x in fields)

    return [
        (r["q"], r["k"], r["mode"])
        for r in rows
        if not any(dominates(s, r) for s in rows)
    ]


def direct(q):
    return prompt(q).replace(
        "Show a short calculation, then end with Answer: followed by the integer.",
        "Give the final integer only.",
    )


def extra_cpu():
    for k in (1, 4):
        probe(
            "BF16",
            k,
            "per_loop",
            [{"text": direct(q), "limit": 64} for q, _ in ITEMS],
            "directcpu",
            True,
        )


def reasoning():
    for q in QUANTS[:2]:
        for k, m in [
            (4, "per_loop"),
            (1, "per_loop"),
            (2, "per_loop"),
            (3, "per_loop"),
            (4, "last_loop"),
        ]:
            req = [{"text": prompt(question), "limit": 96} for question, _ in ITEMS]
            if k == 1:
                target = json.loads((RUN / f"reason-{q}-4-per_loop.json").read_text())
                req.extend(
                    {"text": prompt(question), "force": r["ids"]}
                    for (question, _), r in zip(ITEMS, target, strict=True)
                )
            probe(q, k, m, req, "reason")


def read(name):
    return json.loads((RUN / (name + ".json")).read_text())


def receipt():
    benchmarks = [
        read(f"{q}-{k}-{m}") for q, k, m in product(QUANTS, range(1, 5), MODES)
    ]
    for r in benchmarks:
        pp, tg = r["results"]
        r.update(
            pp512=pp["avg_ts"], tg128=tg["avg_ts"], negative_vram=-r["peak_vram_bytes"]
        )
    files = {
        q: {
            "path": str(model(q)),
            "bytes": model(q).stat().st_size,
            "sha256": next(
                x.split()[0]
                for x in Path("hashes.txt").read_text().splitlines()
                if x.endswith(str(model(q)))
            ),
        }
        for q in QUANTS
    }
    parity = [
        summarize_parity(k, m, read(f"gpu-BF16-{k}-{m}")[1])
        for k, m in product(range(1, 5), MODES)
    ]
    control_rows = [
        summarize_parity(k, m, read(f"control-BF16-{k}-{m}")[0])
        for k, m in product(range(1, 5), MODES)
    ]
    cpus = []
    for k in (1, 4):
        gpu = read(f"gpu-BF16-{k}-per_loop")
        cpu = read(f"cpu-BF16-{k}-per_loop")[0]
        pairs = [{"prompt": SMOKE["text"], "cpu": cpu["ids"], "gpu": gpu[0]["ids"]}]
        for (question, _), c, g in zip(
            ITEMS,
            read(f"directcpu-BF16-{k}-per_loop"),
            gpu[2 if k == 1 else 3 :][:12],
            strict=True,
        ):
            pairs.append({"prompt": direct(question), "cpu": c["ids"], "gpu": g["ids"]})
        cpus.append(
            {
                "k": k,
                "pairs": pairs,
                "exact_sequences": sum(p["cpu"] == p["gpu"] for p in pairs),
                "all_equal": all(p["cpu"] == p["gpu"] for p in pairs),
            }
        )
    reasoning_scores = []
    short_scores = []
    costs = []
    drops = {}
    for q in QUANTS[:2]:
        for k, m in [(i, "per_loop") for i in range(1, 5)] + [(4, "last_loop")]:
            gpu = read(f"gpu-{q}-{k}-{m}")
            start = 1 + int(q == "BF16") + int(k == 4 and m == "per_loop")
            short_scores.append(score(q, k, m, gpu[start : start + 12]))
            reasoning_scores.append(score(q, k, m, read(f"reason-{q}-{k}-{m}")[:12]))
        costs.append(
            spec(
                q,
                benchmarks,
                read(f"reason-{q}-4-per_loop"),
                read(f"reason-{q}-1-per_loop")[12:],
                read(f"gpu-{q}-4-per_loop")[-13]["ms"],
            )
        )
        drops[q] = 1 - reasoning_scores[-2]["tokens"] / reasoning_scores[-5]["tokens"]
    after = {
        f"{k}-{m}": splits(RUN / f"gpu-BF16-{k}-{m}.log")
        for k, m in product(range(1, 5), MODES)
    }
    gates = {
        p.stem: list(map(json.loads, p.read_text().splitlines()))
        for p in RUN.glob("*.gate")
        if p.stem.startswith(("gpu-", "reason-", "control-"))
    }
    state = {
        "gdp_bytes_per_layer": 64 * 3072 * 4,
        "conv_bytes_per_layer": 3 * (3 * 3072 + 4 * 8 * 64) * 4,
        "gdp_layers_k4": 56,
        "measured_k4_cache_mib_at_512": {
            m: {
                kind: float(
                    re.search(pattern, (RUN / f"gpu-BF16-4-{m}.log").read_text(errors="replace"))[1]
                )
                for kind, pattern in (
                    ("kv", r"llama_kv_cache: size =\s+([0-9.]+) MiB"),
                    ("gdp_conv", r"ROCm0 RS buffer size =\s+([0-9.]+) MiB"),
                )
            }
            for m in MODES
        },
        "four_tentative_checkpoints_bytes": 4 * 56 * 230400 * 4,
        "k4_bytes": 56 * 230400 * 4,
        "verify_only_recurrent_and_output_layers": 50,
        "checkpoint_note": "FP32 complete sequence. Freeze committed states during draft. Verify privately, select matched prefix and correction or restore and replay. Watermarks alone cannot undo in-place writes. No rollback kernel was timed.",
    }
    result = {
        "task": RECEIPT.stem,
        "commit": "957aeb2e512bf105175ef5992d61d4e1842c9755",
        "hardware": "MI210 gfx90a HIP:0, rocm-smi -d 1, ROCm 6.2.0",
        "build": "Release, AMDGPU_TARGETS=gfx90a. Separate rocm62.patch disables unavailable FP8 typedef. bench.patch adds KV overrides and gates. Physical placement already correct.",
        "license": "OpenMDW-1.1",
        "hf_revision": "a08b6fd522cfca5b2a5d63cb075073da944125c9",
        "models": files,
        "tbo": {"before": tbo("before/tbo.log"), "after": tbo("tbo.log")},
        "splits": {
            "before": {str(k): splits(f"before/{k}.log") for k in (1, 4)},
            "after": after,
        },
        "cpu_parity": cpus,
        "kestrel": parity,
        "parity_text": PARITY_TEXT,
        "one_shot_prefill": control_rows,
        "control_method": "One batched forward with every logit row enabled, compared to incremental decoding. Additional identical-shape clear-and-replay memcmp for every position.",
        "parity_method": "BF16, one token at a time vs cleared full prefix at every position. FP32 memcmp and symmetric top-1 regret <=1e-5. Identical top-1 does not imply identical logits.",
        "benchmarks": benchmarks,
        "speed_frontier": frontier(benchmarks, ["pp512", "tg128", "negative_vram"]),
        "thermal_method": "Each pp512 and tg128 slot gated under warmup load before three reps. Peak VRAM is sampled total device usage. In-run HBM may exceed 62 C.",
        "probe_gates": gates,
        "eval": reasoning_scores,
        "direct_eval": short_scores,
        "eval_method": {
            "prompt": prompt("{question}"),
            "direct": direct("{question}"),
            "limit": 96,
            "direct_limit": 64,
            "grading": "Terminal integer and EOS required. Capped answers fail. Wall ms includes prefill and greedy generation, excludes loading. Token totals exclude EOS.",
            "length_caveat": "Small bounded non-thinking prompts, not comparable to vendor long reasoning.",
            "k1_to_k4_fraction_shorter": drops,
        },
        "quality_frontier": frontier(
            [dict(r, negative_ms=-r["wall_ms"]) for r in reasoning_scores],
            ["accuracy", "negative_ms"],
        ),
        "self_spec": costs,
        "controller": "SandRunes #322: I=14 R=24 O=14, 3 drafts. Teacher-force k4 tokens at k1 including EOS. Exclude incomplete trailing blocks. Four-token k4 verification timing scaled by 110/124 for hypothetical input reuse. Budget includes rollback and all unmodeled overhead. No integrated speculative speedup claimed.",
        "state": state,
        "zen5_hook": "S2 only after separate CPU allocation. Repeat pp512/tg128 with -ngl 0 -t 48 and identical bench overrides, no GPU gate. No 48T run here.",
        "verdict": {
            "split_gate": all(set(x) == {2} for x in after.values()),
            "cpu_exact": all(r["all_equal"] for r in cpus),
            "per_loop_bit_exact": all(
                r["bit_exact"] for r in parity if r["mode"] == "per_loop"
            ),
            "per_loop_tie_safe": all(
                r["tie_safe"] for r in parity + control_rows if r["mode"] == "per_loop"
            ),
            "replay_bit_exact": all(all(r["replay_exact"]) for r in control_rows),
            "one_shot_per_loop_tie_safe": all(
                r["tie_safe"] for r in control_rows if r["mode"] == "per_loop"
            ),
            "fresh_prefix_per_loop_tie_safe": all(
                r["tie_safe"] for r in parity if r["mode"] == "per_loop"
            ),
            "decision": "Keep ROCm placement fix. Hold exact-parity promotion. Self-spec remains experimental pending integrated rollback measurements.",
        },
    }
    RECEIPT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def all_runs():
    cpu_run()
    extra_cpu()
    bench()
    gpu_run()
    reasoning()
    control()
    receipt()


if __name__ == "__main__":
    import argparse

    actions = {
        "gate": gate,
        "bench": bench,
        "cpu": cpu_run,
        "extra_cpu": extra_cpu,
        "gpu": gpu_run,
        "reason": reasoning,
        "control": control,
        "receipt": receipt,
        "all": all_runs,
    }
    parser = argparse.ArgumentParser(
        description="Resume MI210 evaluation from local models and built binaries. See reproduce.sh for prerequisites."
    )
    parser.add_argument("stage", choices=actions)
    actions[parser.parse_args().stage]()
