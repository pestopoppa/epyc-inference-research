#!/usr/bin/env python3
"""Evaluate paired LoCoMo question samples on one Colab CUDA GPU.

Stage a DeltaMem checkout with dependencies, a local HF model snapshot, adapter
directory, and locomo10.json. Use --out as the parent of the dedicated Gate 3
namespace. The same command resumes completed arm/question cells. Both arms use
the upstream official full-history prompt and greedy decoding, with the adapter
attached only for the DeltaMem arm.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from statistics import mean

from run_m12b_beam_colab import checkpoint, digest, file_sha, import_from, publish

ARMS = ("baseline", "deltamem")


def tree_pin(root, pattern):
    files = sorted(path for path in root.rglob(pattern) if path.is_file()
                   and "__pycache__" not in path.parts and ".git" not in path.relative_to(root).parts)
    if not files:
        raise ValueError(f"no matching input files in {root}")
    return digest({str(path.relative_to(root)): file_sha(path) for path in files})


def select_questions(samples, count, seed):
    if not 30 <= count <= 50:
        raise ValueError("sample count must be between 30 and 50")
    groups = []
    seen = set()
    rng = random.Random(seed)
    for i, sample in enumerate(samples):
        sid = str(sample["sample_id"])
        if sid in seen:
            raise ValueError(f"duplicate LoCoMo sample ID {sid}")
        seen.add(sid)
        eligible = [(i, j) for j, qa in enumerate(sample["qa"])
                    if int(qa["category"]) in (1, 2, 3, 4)]
        rng.shuffle(eligible)
        if eligible:
            groups.append(eligible)
    rng.shuffle(groups)
    tasks = []
    while groups and len(tasks) < count:
        for group in groups:
            tasks.append(group.pop())
            if len(tasks) == count:
                return tasks
        groups = [group for group in groups if group]
    raise ValueError(f"only {len(tasks)} eligible LoCoMo questions")


class GPUBackend:
    def __init__(self, args):
        self.args = args
        self.api = import_from(args.deltamem_root, "deltamem.eval.locomo_delta")
        self.model = None
        self.settings = {"model_path": str(args.model_path.resolve()), "device": args.device,
                         "dtype": args.dtype, "attn_implementation": "sdpa"}
        if not self.api.torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Gate 3")

    def start(self, arm):
        if self.model is None:
            self.model, self.tokenizer = self.api.load_base_model(**self.settings)
        if arm == "deltamem":
            self.api.set_all_seeds(self.args.seed)
            self.api.attach_delta_adapter_in_place(
                self.model, adapter_dir=self.args.adapter_dir, rank=8, alpha=16.0,
                beta_bias_init=-1.5, rankwise_gates=True, output_init="base_slice", online_gain=0.05,
            )

    def evaluate(self, sample, index):
        qa = sample["qa"][index]
        raw, prediction = self.api.generate_official_full_history_answer(
            self.model, self.tokenizer, self.args.device, sample, qa,
            question_index=index, seed=self.args.seed, max_new_tokens=self.args.max_new_tokens,
            answer_reserve_tokens=self.args.max_new_tokens, do_sample=False,
        )
        return {"prediction": prediction, "raw_prediction": raw,
                "score": float(self.api.score_locomo_prediction(qa, prediction))}


def run(args, backend_factory=GPUBackend):
    if not 1 <= args.max_new_tokens <= 512:
        raise ValueError("--max-new-tokens must be 1–512")
    raw = args.data_file.read_bytes()
    samples = json.loads(raw)
    tasks = select_questions(samples, args.samples, args.seed)
    cohort = [{"sample_id": str(samples[i]["sample_id"]), "question_index": j,
               "category": int(samples[i]["qa"][j]["category"])} for i, j in tasks]
    output = args.out / "deltamem-gate3-locomo"
    manifest = {
        "schema": "wave4b.locomo.v1", "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "source_sha256": tree_pin(args.deltamem_root / "deltamem", "*.py"),
        "runner_sha256": file_sha(Path(__file__)),
        "model_path": str(args.model_path.resolve()), "model_sha256": tree_pin(args.model_path, "*"),
        "adapter_path": str(args.adapter_dir.resolve()), "adapter_sha256": tree_pin(args.adapter_dir, "*"),
        "device": args.device, "dtype": args.dtype, "seed": args.seed, "cohort": cohort,
        "protocol": "paired official full history, greedy, categories 1–4, round-robin conversations",
        "max_new_tokens": args.max_new_tokens,
    }
    with checkpoint(output / "progress.jsonl", manifest) as (done, save):
        backend = None
        for arm in ARMS:
            pending = [(n, i, j) for n, (i, j) in enumerate(tasks) if f"{arm}/{n}" not in done]
            if not pending:
                continue
            if backend is None:
                backend = backend_factory(args)
            backend.start(arm)
            for n, i, j in pending:
                started = time.monotonic()
                result = backend.evaluate(samples[i], j)
                if not 0 <= result["score"] <= 1:
                    raise ValueError("invalid LoCoMo score")
                save(f"{arm}/{n}", {**result, **cohort[n], "elapsed_s": time.monotonic() - started})
        differences = [done[f"deltamem/{n}"]["score"] - done[f"baseline/{n}"]["score"]
                       for n in range(len(tasks))]
        report = {
            "manifest": manifest, "paired_questions": len(tasks), "records": done,
            "mean_scores": {arm: mean(done[f"{arm}/{n}"]["score"] for n in range(len(tasks)))
                            for arm in ARMS},
            "mean_elapsed_s": {
                arm: mean(done[f"{arm}/{n}"]["elapsed_s"] for n in range(len(tasks))) for arm in ARMS
            },
            "paired_mean_delta": mean(differences),
            "delta_wins": sum(d > 0 for d in differences),
            "delta_losses": sum(d < 0 for d in differences),
            "ties": sum(d == 0 for d in differences),
            "diagnostic_rule": "A complete paired CUDA cohort establishes compatibility. "
                               "Report observed latency and score differences for this subset only.",
        }
        publish(output / "DELTAMEM-GATE3-LOCOMO.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deltamem-root", "data-file", "model-path", "adapter-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", choices=["cuda:0"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=40, choices=range(30, 51), metavar="30–50")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    cache = args.out.resolve() / "deltamem-gate3-locomo" / "cache"
    for variable in ("HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME"):
        os.environ[variable] = str(cache / variable.lower())
    run(args)


if __name__ == "__main__":
    main()
