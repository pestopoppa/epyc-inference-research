#!/usr/bin/env python3
"""Train, calibrate and export one KnowLine DM counterfactual adapter in Colab.

Stage the two JSONL files and summary.json together. With the production trainer
dependencies and llama.cpp converter available, run:

    python colab_dm_counterfactual_v2_lora.py --dataset-dir /content/dataset \
        --out-dir /content/output --drive-ckpt-dir /content/drive/MyDrive/dm-v2
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import colab_common as cc
import colab_dm_transition_lora as transition
from extract_dm_counterfactual_v2 import EDGES, HOLDOUT_N, PREFIX, audit_splits, jsonl

QUESTIONS = {
    "pre_routing": transition.QUESTIONS["ingress"],
    "post_frontdoor": transition.QUESTIONS["post_frontdoor"],
    "post_specialist": transition.QUESTIONS["post_specialist"],
    "fast_worker_gate": (
        ("decision", "Should this request be routed to worker_fast?",
         ("yes", "no"),
         ("Use worker_fast for this request.", "Continue through the standard routing path.")),
    ),
}


def read_dataset(root):
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text())
    holdout = set(summary["t4_holdout_qids"])
    if len(holdout) != HOLDOUT_N or summary["t4_holdout_overlap"] != 0:
        raise ValueError("Invalid T4 holdout receipt")
    data = {edge: {"train": [], "val": []} for edge in EDGES}
    hashes = {"summary.json": cc.sha256_file(summary_path)}
    splits = {}
    for split in ("train", "val"):
        path = root / f"{PREFIX}_{split}.jsonl"
        digest = cc.sha256_file(path)
        if digest != summary["sha256"][path.name]:
            raise ValueError(f"Dataset hash mismatch: {path}")
        hashes[path.name] = digest
        splits[split] = list(jsonl(path))
        task_keys = set()
        for row in splits[split]:
            edge, metadata = row["edge"], row["metadata"]
            qid = metadata["question_id"]
            task_key = (edge, row["task_id"])
            if (row["split"] != split or not isinstance(qid, str) or not qid
                    or metadata["group_key"] != qid or task_key in task_keys):
                raise ValueError(f"Invalid record identity in {path}")
            if row["task_id"] not in (qid, f"{qid}:coder_escalation", f"{qid}:architect_general"):
                raise ValueError(f"Invalid task ID in {path}")
            task_keys.add(task_key)
            transition.render_native_knowline_example(
                edge, row["features"], row["labels"], questions=QUESTIONS,
            )
            data[edge][split].append(row)
    audit_splits(splits, holdout)
    if any(not rows for edge in data.values() for rows in edge.values()):
        raise ValueError("At least one split lacks a required edge")
    return data, hashes


def collect_logits(model, tokenizer, encode_row, rows):
    """Score only native answer keys and replay the predicted key at the next cue."""
    import torch

    model.eval()
    base = model.get_base_model()
    results = {}
    with torch.inference_mode():
        for edge, questions in QUESTIONS.items():
            items = [encode_row(row) for row in rows if row["edge"] == edge]
            items.sort(key=lambda item: len(item["input_ids"]))
            for start in range(0, len(items), 8):
                batch = items[start:start + 8]
                sequences = [item["input_ids"].copy() for item in batch]
                positions = [[i for i, label in enumerate(item["labels"]) if label != -100]
                             for item in batch]
                for step, (qid, _, options, _) in enumerate(questions):
                    keys = [tokenizer(key, add_special_tokens=False)["input_ids"]
                            for key in "ABCD"[:len(options)]]
                    if any(len(key) != 1 for key in keys):
                        raise ValueError(f"Non-single-token choice for {edge}/{qid}")
                    key_ids = [key[0] for key in keys]
                    ends = [pos[step] for pos in positions]
                    width = max(ends)
                    ids = torch.tensor([seq[:end] + [tokenizer.pad_token_id] * (width - end)
                                        for seq, end in zip(sequences, ends)], device=model.device)
                    mask = torch.arange(width, device=model.device) < torch.tensor(
                        ends, device=model.device
                    )[:, None]
                    hidden = base.model(input_ids=ids, attention_mask=mask.long(),
                                        use_cache=False).last_hidden_state
                    logits = base.lm_head(hidden[range(len(batch)), [end - 1 for end in ends]])
                    scores = logits[:, key_ids].float().cpu().numpy()
                    gold = [key_ids.index(item["labels"][end]) for item, end in zip(batch, ends)]
                    results.setdefault((edge, qid), []).append((scores, gold))
                    for seq, end, choice in zip(sequences, ends, scores.argmax(axis=1)):
                        seq[end] = key_ids[choice]
    return results


def calibration_metrics(batches):
    import numpy as np
    from scipy.optimize import minimize_scalar
    from scipy.special import log_softmax
    from sklearn.metrics import roc_auc_score

    scores = np.concatenate([scores for scores, _ in batches]).astype("float64")
    gold = np.concatenate([gold for _, gold in batches])
    rows = np.arange(len(gold))
    n_classes = scores.shape[1]

    def nll(log_temperature):
        return -log_softmax(scores / math.exp(log_temperature), axis=1)[rows, gold].mean()

    if len(set(gold)) > 1:
        fit = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20)), method="bounded")
        if not fit.success:
            raise RuntimeError("Temperature fitting failed")
        log_temp = min((0.0, float(fit.x)), key=nll)
    else:
        log_temp = 0.0

    def metrics(temperature):
        probs = np.exp(log_softmax(scores / temperature, axis=1))
        confident = probs.max(axis=1)
        correct = probs.argmax(axis=1) == gold
        bins = np.minimum((confident * 15).astype(int), 14)
        ece = 0.0
        for bucket in range(15):
            take = bins == bucket
            if take.any():
                ece += take.mean() * abs(correct[take].mean() - confident[take].mean())
        aucs = {str(i): float(roc_auc_score(gold == i, probs[:, i]))
                for i in range(n_classes) if (gold == i).any() and (gold != i).any()}
        auc = aucs.get("1") if n_classes == 2 else (
            float(np.mean(list(aucs.values()))) if len(aucs) == n_classes else None
        )
        return {"ece_15bin": float(ece), "auroc": auc, "auroc_ovr_by_option": aucs,
                "accuracy": float(correct.mean()), "nll": float(nll(math.log(temperature)))}

    temperature = math.exp(log_temp)
    return {"n": len(gold), "temperature": temperature, "temperature_fitted": len(set(gold)) > 1,
            "uncalibrated": metrics(1.0), "calibrated": metrics(temperature)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--drive-ckpt-dir", type=Path, required=True)
    parser.add_argument("--convert-script", type=Path, default=Path("llama.cpp/convert_lora_to_gguf.py"))
    parser.add_argument("--base-gguf", type=Path, default=transition.BASE_GGUF)
    parser.add_argument("--rank", type=int, choices=(8, 16), default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.max_steps == 0 or args.max_steps < -1 or args.epochs < 1 or not 0 < args.lr < math.inf:
        parser.error("Use positive epochs and learning rate, and positive max steps or -1")
    data, hashes = read_dataset(args.dataset_dir)
    name = f"KnowLine-4B-Gen5.5-dm-counterfactual-v2-r{args.rank}"
    adapter = args.out_dir / name
    gguf = args.out_dir / f"{name}-f16.gguf"
    command = [sys.executable, str(args.convert_script), str(adapter),
               "--outfile", str(gguf), "--outtype", "f16"]
    plan = {"base_model": transition.MODEL, "dataset_sha256": hashes,
            "adapters": {"multitask": {"config": transition.lora_config(args.rank),
                                      "adapter_dir": str(adapter), "gguf": str(gguf),
                                      "export_command": command}},
            "epochs": args.epochs, "max_steps": args.max_steps, "seed": 42, "learning_rate": args.lr,
            "t4_holdout_overlap": 0, "llama_server": {"multitask":
                transition.build_llama_server_lora_args({"multitask": gguf}, args.base_gguf)}}
    cc.write_atomic(args.out_dir / "dm_lora_plan.json", json.dumps(plan, indent=2).encode())
    if args.dry_run:
        return
    cc.require_colab()
    if not args.convert_script.is_file():
        raise FileNotFoundError(args.convert_script)
    args.seed = 42
    args.smoke_resume = False
    args.mask_loss_assistant_only = True
    args.prompt_format = "native_knowline"
    args.skip_gguf_export = True  # Export below and propagate converter errors.

    def calibrate(model, tokenizer, encode_row, rows):
        edges = {edge: {} for edge in EDGES}
        for (edge, qid), batches in collect_logits(model, tokenizer, encode_row, rows).items():
            options = next(question[2] for question in QUESTIONS[edge] if question[0] == qid)
            edges[edge][qid] = {"options": options, **calibration_metrics(batches)}
        receipt = {"split": "val", "temperature_fit_split": "val",
                   "dataset_sha256": hashes, "edges": edges}
        cc.write_atomic(args.out_dir / "validation_calibration.json",
                        json.dumps(receipt, indent=2, allow_nan=False).encode())

    transition.train(args, data, plan, questions=QUESTIONS, on_adapter_ready=calibrate)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as temporary:
        pending = Path(temporary) / gguf.name
        subprocess.run([*command[:-3], str(pending), *command[-2:]], check=True)
        with pending.open("rb") as file:
            if file.read(4) != b"GGUF":
                raise ValueError("Converter did not write a GGUF adapter")
        pending.replace(gguf)
    manifest = {**plan, "gguf_sha256": cc.sha256_file(gguf),
                "calibration_sha256": cc.sha256_file(args.out_dir / "validation_calibration.json")}
    cc.write_atomic(args.out_dir / "dm_lora_manifest.json", json.dumps(manifest, indent=2).encode())


if __name__ == "__main__":
    main()
