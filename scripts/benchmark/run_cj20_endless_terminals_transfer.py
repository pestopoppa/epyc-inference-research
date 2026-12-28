"""Measure checkpoint perplexity on seeded CJ-20 corpora."""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path("/mnt/raid0/llm")
RECEIPT = ROOT / "tmp/cj20_endless_terminals_transfer_receipt.json"
SCHEMA = "epyc.benchmarks.cj20_endless_terminals_transfer.v1"
SEED = 20261228
DATASETS = {
    "endless_terminals": ("endless-terminals", 2492, "26ecf78458e7f756e4d06780d5fbf3dd78e91815"),
    "tb20": ("terminal-bench-2", 89, "2fd12b88aafdd04a52c298e3940bcb189f9766d6"),
}
UNSOUND = ROOT / "epyc-inference-research/benchmarks/terminal_bench/tb21_unsound_tasks.yaml"
POOL = Path("/workspace/repos/epyc-inference-research/benchmarks/prompts/question_pool.jsonl")
MODELS = {
    "base_q4": ROOT / "models/unsloth/Qwen3-8B-GGUF"
    / "a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf",
    "sft_q4": ROOT / "models/obiwan96-qwen3-8b-openthinker-sft-endless-terminals-Q4_K_M.gguf",
    "sft_q8": ROOT / "models/obiwan96-qwen3-8b-openthinker-sft-endless-terminals-Q8_0.gguf",
}
BINARY = ROOT / "kernels/builds/cpu-20261210-fdfabc802-v12/bin/llama-perplexity"
PIN = ["nice", "-n", "19", "taskset", "-c", "28-31"]
FLAGS = ["-t", "4", "-c", "512", "--chunks", "24", "-ngl", "0"]
NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
FINAL = re.compile(rf"Final estimate:\s*PPL\s*=\s*{NUMBER}\s*\+/-\s*{NUMBER}")


def file_info(path):
    with path.open("rb") as stream:
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def dataset_info(path, expected_count, expected_sha):
    tasks = sorted(p.parent for p in path.glob("*/instruction.md"))
    sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if (len(tasks), sha) != (expected_count, expected_sha):
        raise ValueError(f"{path}: found {len(tasks)} tasks at {sha}")
    disk_bytes = int(subprocess.check_output(["du", "-s", "-B1", path]).split()[0])
    return tasks, {"path": str(path), "task_count": len(tasks), "git_sha": sha,
                   "disk_bytes": disk_bytes}


def terminal_text(task, require_solution):
    instruction = (task / "instruction.md").read_text(encoding="utf-8")
    solution = task / "solution/solve.sh"
    if require_solution or solution.is_file():
        return f"{instruction}\n\n{solution.read_text(encoding='utf-8')}"
    return instruction


def retention_rows(pool, count=80):
    candidates = {}
    with pool.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row.get("suite") == "general" and not row.get("image_path")
                    and isinstance(row.get("expected"), str) and row["expected"].strip()
                    and isinstance(row.get("prompt"), str) and row["prompt"].strip()):
                candidates[row["id"]] = f'{row["prompt"]}\n\n{row["expected"]}'
    ids = random.Random(SEED).sample(sorted(candidates), count)
    return [(key, candidates[key]) for key in ids]


def build_corpora(directory, endless, tb20, unsound_ids, pool):
    selected = random.Random(SEED).sample(sorted(endless), 50)
    tb_rows = [(p.name, terminal_text(p, True)) for p in sorted(tb20)]
    rows = {
        "endless_terminals_id": [(p.name, terminal_text(p, False)) for p in selected],
        "tb20_full": tb_rows,
        "tb20_sound": [(key, body) for key, body in tb_rows if key not in unsound_ids],
        "general_retention": retention_rows(pool),
    }
    paths, metadata = {}, {}
    for name, entries in rows.items():
        path = directory / f"{name}.txt"
        path.write_text("\n\n".join(body for _, body in entries) + "\n", encoding="utf-8")
        paths[name] = path
        metadata[name] = {**file_info(path), "count": len(entries),
                          "ids": [key for key, _ in entries]}
    return paths, metadata


def parse_ppl(output):
    match = FINAL.search(output)
    if not match:
        raise ValueError("Missing final perplexity estimate")
    return tuple(map(Decimal, match.groups()))


def evaluate(model, corpus, log, mock_output=None):
    if mock_output is None:
        command = [*PIN, str(BINARY), *FLAGS, "-m", str(model), "-f", str(corpus)]
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(command, env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    else:
        log.write_text(mock_output, encoding="utf-8")
    output = log.read_text(encoding="utf-8", errors="replace")
    chunks = re.search(r"perplexity: calculating perplexity over (\d+) chunks", output)
    return parse_ppl(output), int(chunks[1]) if chunks else None


def deltas(results):
    gains = {}
    changes = {}
    for name, models in results.items():
        base, q4, q8 = (models[key][0] for key in MODELS)
        gains[name] = (base - q4) / base
        changes[name] = {
            "sft_q4_minus_base": float(q4 - base),
            "sft_q8_minus_base": float(q8 - base),
            "sft_q8_minus_sft_q4": float(q8 - q4),
            "sft_q4_rel_gain": float(gains[name]),
        }
    id_gain = gains["endless_terminals_id"]
    ratio = gains["tb20_sound"] / id_gain if id_gain else None
    return changes, float(ratio) if ratio is not None else None


def run(receipt, dry_run):
    directory = Path(tempfile.mkdtemp(prefix="cj20_transfer_", dir=receipt.parent))
    print(f"Corpora and evaluation logs: {directory}", flush=True)
    tasks, datasets = {}, {}
    for key, (folder, count, sha) in DATASETS.items():
        tasks[key], datasets[key] = dataset_info(ROOT / "datasets" / folder, count, sha)
    unsound_ids = {row["task"] for row in yaml.safe_load(UNSOUND.read_text())["tasks"]}
    paths, corpora = build_corpora(directory, tasks["endless_terminals"], tasks["tb20"],
                                  unsound_ids, POOL)
    checkpoints = {name: file_info(path) for name, path in MODELS.items()}
    measurements, results = {}, {}
    for corpus_index, (name, path) in enumerate(paths.items()):
        results[name], measurements[name] = {}, {}
        for model_index, (key, model) in enumerate(MODELS.items()):
            base = 12 + corpus_index
            mock_ppl = [base, base - Decimal("2.0") / (corpus_index + 1),
                        base - Decimal("2.0") / (corpus_index + 1) - Decimal("0.1")]
            mock = f"Final estimate: PPL = {mock_ppl[model_index]} +/- 0.1" if dry_run else None
            log = directory / f"{name}.{key}.log"
            print(f"Running {name} / {key}", flush=True)
            estimate, chunks = evaluate(model, path, log, mock)
            results[name][key] = estimate
            ppl, error = estimate
            measurements[name][key] = {"ppl": float(ppl), "error": float(error),
                                       "chunks": chunks, "log": str(log)}
            print(f"{name} / {key}: {ppl} +/- {error}", flush=True)

    changes, ratio = deltas(results)
    payload = {
        "schema": SCHEMA, "seed": SEED, "dry_run": dry_run,
        "datasets": datasets, "checkpoints": checkpoints,
        "unsound_list": {**file_info(UNSOUND), "ids": sorted(unsound_ids),
                         "excluded_from_tb20": sorted(unsound_ids & set(corpora["tb20_full"]["ids"]))},
        "question_pool": file_info(POOL), "corpora": corpora,
        "evaluation": {"env": {"HIP_VISIBLE_DEVICES": "-1"}, "argv": [*PIN, str(BINARY), *FLAGS]},
        "results": measurements, "deltas": changes, "transfer_ratio": ratio,
    }
    temporary = directory / receipt.name
    temporary.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Mock perplexity subprocesses")
    parser.add_argument("--receipt", type=Path, help="Override the output receipt path")
    args = parser.parse_args()
    default = RECEIPT.with_suffix(".dry-run.json") if args.dry_run else RECEIPT
    run(args.receipt or default, args.dry_run)


if __name__ == "__main__":
    main()
