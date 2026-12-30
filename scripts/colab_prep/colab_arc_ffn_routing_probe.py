"""Frozen Qwen routing probes and a self-contained CPU smoke run."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

PRECISIONS = {"fp_bf16": None, "quant_w8": 8, "quant_w4": 4}
ROUTING_NAMES = ("peak_weight", "entropy", "sparsity", "top3_pos_sin", "top3_pos_cos")
DISTANCE_BUCKETS = ("local", "mid", "distant", "sink")


def routing_stats(attention):
    """Compute statistics on one or more causal rows sharing a valid prefix."""
    alpha = np.asarray(attention, dtype=np.float64)
    n = alpha.shape[-1]
    raw_entropy = -(alpha * np.log(alpha + 1e-12)).sum(axis=-1)
    entropy = np.clip(raw_entropy / np.log(n), 0, 1) if n > 1 else np.zeros_like(raw_entropy)
    # Stable ties favor the earliest source, including for the dominant label.
    top = np.argsort(-alpha, axis=-1, kind="stable")[..., :3]
    phase = np.pi * top / n
    summary = np.stack(
        (alpha.max(axis=-1), entropy, (alpha > 1 / n).mean(axis=-1),
         np.sin(phase).mean(axis=-1), np.cos(phase).mean(axis=-1)), axis=-1
    )
    source = top[..., 0]
    relative = np.minimum(7, 8 * source // max(1, n - 1))
    distance = n - 1 - source
    # Position zero takes precedence over distance. Other sources use token offsets.
    distance_class = np.where(source == 0, 3, np.where(distance <= 16, 0,
                              np.where(distance <= 128, 1, 2)))
    return summary, np.maximum(raw_entropy, 0), relative, distance_class


def effective_rank(matrix):
    """Roy–Vetterli effective rank, optionally over a batch of matrices."""
    singular = torch.linalg.svdvals(torch.as_tensor(matrix).float())
    total = singular.sum(dim=-1, keepdim=True)
    probability = singular / torch.where(total > 0, total, 1)
    entropy = -torch.special.xlogy(probability, probability).sum(dim=-1)
    return torch.where(total.squeeze(-1) > 0, entropy.exp(), 0)


def fake_quantize(weight, bits):
    """Symmetric fake quantization with one scale per output channel."""
    limit = (1 << (bits - 1)) - 1
    values = weight.float()
    scale = values.abs().amax(dim=1, keepdim=True) / limit
    scale = torch.where(scale > 0, scale, 1)
    return ((values / scale).round().clamp(-limit, limit) * scale).to(weight.dtype)


def prompt_split(prompt_ids):
    ids = np.unique(prompt_ids)
    if len(ids) < 2:
        raise ValueError("At least two prompts are required")
    shuffled = np.random.default_rng(42).permutation(ids)
    validation = np.isin(prompt_ids, shuffled[:max(1, len(ids) // 4)])
    return ~validation, validation


def ridge_predict(x_train, targets, x_val, penalty=1.0):
    """Train-standardized ridge with an unpenalized intercept."""
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1)
    x = (x_train - center) / scale
    val = (x_val - center) / scale
    intercept = targets.mean(axis=0)
    centered = targets - intercept
    if x.shape[1] > x.shape[0]:
        gram = x @ x.T
        gram.flat[:: len(gram) + 1] += penalty
        return (val @ x.T) @ np.linalg.solve(gram, centered) + intercept
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += penalty
    return val @ np.linalg.solve(gram, x.T @ centered) + intercept


def linear_classify(x_train, labels, x_val):
    classes, encoded = np.unique(labels, return_inverse=True)
    scores = ridge_predict(x_train, np.eye(len(classes))[encoded], x_val)
    return classes[scores.argmax(axis=1)]


def r_squared(truth, predicted):
    total = ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)
    error = ((truth - predicted) ** 2).sum(axis=0)
    return [float(1 - err / var) if var > 1e-12 else None
            for err, var in zip(error, total)]


def calibration_corpus():
    """Each passage links a distinct set of records and ends with reasoning tasks."""
    passages = []
    for prompt in range(32):
        records = []
        order = np.random.default_rng(prompt).permutation(48)
        for k in order:
            k = int(k)
            crates = 12 + (prompt * 17 + k * 7) % 79
            damaged = (prompt + k) % 9
            records.append(
                f"Archive entry {prompt}-{k}: the dispatch from port P{prompt}-{k} "
                f"went to depot D{prompt}-{(k + 5) % 48}. The receiving clerk at "
                f"D{prompt}-{k} recorded a transfer to station S{prompt}-{(k + 9) % 48}. "
                f"The inventory at S{prompt}-{k} contained {crates} crates, including "
                f"{damaged} damaged crates. Each usable crate held {4 + k % 7} instruments. "
                f"Reconciliation memo: trace port P{prompt}-{k} through its depot to the "
                "receiving station, retrieve its inventory and compute the number of usable "
                "instruments. Compare that answer with the shipment from the next port."
            )
        passages.append("\n".join(records))
    return passages


class DummyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(64, 64, bias=False)
        self.k_proj = nn.Linear(64, 64, bias=False)
        self.v_proj = nn.Linear(64, 64, bias=False)
        self.o_proj = nn.Linear(64, 64, bias=False)

    def forward(self, hidden, mask):
        q, k, v = (proj(hidden).reshape(1, -1, 4, 16).transpose(1, 2)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        alpha = (q.float() @ k.float().transpose(-1, -2) / 4).masked_fill(
            mask, -torch.inf
        ).softmax(dim=-1).to(v.dtype)
        mixed = (alpha @ v).transpose(1, 2).reshape(1, -1, 64)
        return self.o_proj(mixed), alpha


class DummyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = DummyAttention()
        self.input_layernorm = nn.LayerNorm(64)
        self.post_attention_layernorm = nn.LayerNorm(64)
        self.mlp = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64))

    def forward(self, hidden, mask):
        projected, alpha = self.self_attn(self.input_layernorm(hidden), mask)
        hidden = hidden + projected
        return hidden + self.mlp(self.post_attention_layernorm(hidden)), alpha


class DummyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(256, 64)
        self.layers = nn.ModuleList(DummyLayer() for _ in range(4))

    def forward(self, input_ids, **kwargs):
        positions = torch.arange(input_ids.shape[-1], device=input_ids.device)
        mask = positions[:, None] < positions
        hidden = self.embed_tokens(input_ids) + self.embed_tokens(positions) * 0.3
        attentions = []
        for layer in self.layers:
            hidden, alpha = layer(hidden, mask)
            attentions.append(alpha)
        return tuple(attentions)


def select_layers(count):
    return np.linspace(2, count - 3, 5, dtype=int).tolist() if count >= 9 else list(range(count))


def sample_queries(length, count):
    return np.unique(np.linspace(max(0, length // 4 - 1), length - 1, count, dtype=int))


def collect(backbone, layers, tokens, length, dry_run):
    rows = {index: [] for index in layers}
    captures = {}
    hooks = []
    queries = sample_queries(length, 4 if dry_run else 8)
    device = backbone.embed_tokens.weight.device

    def capture(index, name):
        def hook(module, inputs, output=None):
            captures[index, name] = (inputs[0] if output is None else output).detach()
        return hook

    for index in layers:
        layer = backbone.layers[index]
        hooks.extend((
            layer.self_attn.v_proj.register_forward_hook(capture(index, "values")),
            layer.self_attn.o_proj.register_forward_pre_hook(capture(index, "y")),
            layer.post_attention_layernorm.register_forward_pre_hook(capture(index, "h")),
        ))
    try:
        for prompt, ids in enumerate(tokens):
            input_ids = ids[:, :length].to(device)
            output = backbone(input_ids=input_ids, output_attentions=True, use_cache=False)
            attentions = output if dry_run else output.attentions
            for index in layers:
                alpha = attentions[index][0, :, queries, :].float().cpu().numpy()
                heads = alpha.shape[0]
                y = captures[index, "y"][0, queries].float().cpu().numpy()
                h = captures[index, "h"][0, queries].float().cpu().numpy()
                head_dim = y.shape[-1] // heads
                # Value projections are shared by query-head groups in Qwen GQA.
                values = captures[index, "values"][0].reshape(length, -1, head_dim)
                ranks = effective_rank(values.transpose(0, 1)).cpu().numpy()
                ranks = np.repeat(ranks, heads // len(ranks))
                summaries = [routing_stats(alpha[:, j, :query + 1])
                             for j, query in enumerate(queries)]
                routing, raw_entropy, relative, distance = map(np.stack, zip(*summaries))
                rows[index].append((prompt, y.reshape(len(queries), heads, head_dim),
                                    h, routing, raw_entropy, relative, distance, ranks))
            captures.clear()
            del output, attentions
    finally:
        for hook in hooks:
            hook.remove()
    return rows


def evaluate(rows):
    prompts = np.repeat([row[0] for row in rows], len(rows[0][1]))
    y, h, routing, raw, relative, distance = (
        np.concatenate([row[column] for row in rows]) for column in range(1, 7)
    )
    train, val = prompt_split(prompts)
    rank = np.stack([row[7] for row in rows]).mean(axis=0)
    head_results = []
    for head in range(y.shape[1]):
        head_y, head_r = y[:, head], routing[:, head]
        targets = np.column_stack((head_r, raw[:, head]))
        features = {
            "y": head_y, "h": h, "y_plus_r": np.column_stack((head_y, head_r)),
            "y_plus_r_without_sparsity": np.column_stack((head_y, np.delete(head_r, 2, axis=1))),
        }
        continuous = {
            name: dict(zip((*ROUTING_NAMES, "raw_entropy"), r_squared(
                targets[val], ridge_predict(x[train], targets[train], x[val])
            ))) for name, x in (("y", head_y), ("h", h))
        }
        classification = {}
        for target_name, labels in (("relative_position", relative[:, head]),
                                    ("peak_source_distance", distance[:, head])):
            accuracy = {name: float(np.mean(
                linear_classify(x[train], labels[train], x[val]) == labels[val]
            )) for name, x in features.items()}
            accuracy["recovery_fraction"] = (
                (accuracy["y_plus_r"] - accuracy["y"]) / max(1e-6, 1 - accuracy["y"])
            )
            classification[target_name] = accuracy
        head_results.append({"head": head, "effective_rank": float(rank[head]),
                             "r2": continuous, "accuracy": classification})

    def mean_metric(values):
        defined = [value for value in values if value is not None]
        return float(np.mean(defined)) if defined else None

    average_r2 = {
        feature: {metric: mean_metric([head["r2"][feature][metric] for head in head_results])
                  for metric in (*ROUTING_NAMES, "raw_entropy")}
        for feature in ("y", "h")
    }
    average_accuracy = {}
    for target in ("relative_position", "peak_source_distance"):
        metrics = {key: mean_metric([head["accuracy"][target][key] for head in head_results])
                   for key in features}
        metrics["recovery_fraction"] = (
            (metrics["y_plus_r"] - metrics["y"]) / max(1e-6, 1 - metrics["y"])
        )
        average_accuracy[target] = metrics
    return {"r2": average_r2, "accuracy": average_accuracy, "heads": head_results,
            "effective_rank": float(rank.mean()),
            "train_prompt_ids": np.unique(prompts[train]).tolist(),
            "validation_prompt_ids": np.unique(prompts[val]).tolist(),
            "train_samples_per_head": int(train.sum()), "validation_samples_per_head": int(val.sum())}


def export(receipt, out_dir, out_tar):
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "eval_receipt.json"
    checksums = out_dir / "SHA256SUMS"
    if out_tar.resolve() in {report.resolve(), checksums.resolve()}:
        raise ValueError("The tar path must differ from the receipt and checksum paths")
    report.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    checksums.write_text(f"{hashlib.sha256(report.read_bytes()).hexdigest()}  {report.name}\n")
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as archive:
        for path in (report, checksums):
            archive.add(path, arcname=path.name)


@torch.inference_mode()
def run(args):
    lengths = (32, 64) if args.dry_run else (128, 512, 1024)
    if args.dry_run:
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        backbone = DummyBackbone().to(torch.bfloat16)
        tokens = [torch.randint(0, 256, (1, max(lengths))) for _ in range(8)]
    else:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
        tokens = [tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=max(lengths)).input_ids for text in calibration_corpus()]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        backbone = AutoModel.from_pretrained(
            args.checkpoint, torch_dtype=torch.bfloat16, attn_implementation="eager",
            output_attentions=True,
        ).to(device)
    if any(ids.shape[-1] != max(lengths) for ids in tokens):
        raise ValueError("Every calibration passage must cover the longest sequence")
    backbone.eval().requires_grad_(False)
    layers = select_layers(len(backbone.layers))
    # Quantize every layer from its original weights so conditions are independent.
    weights = [(module.weight, module.weight.detach().clone())
               for layer in backbone.layers
               for module in (layer.self_attn.v_proj, layer.self_attn.o_proj)]
    tables = []
    for precision, bits in PRECISIONS.items():
        for weight, original in weights:
            weight.copy_(original if bits is None else fake_quantize(original, bits))
        for length in lengths:
            rows = collect(backbone, layers, tokens, length, args.dry_run)
            for layer in layers:
                tables.append({"precision": precision, "seq_len": length, "layer": layer,
                               **evaluate(rows[layer])})
    baseline = {(row["seq_len"], row["layer"]): row["effective_rank"]
                for row in tables if row["precision"] == "fp_bf16"}
    for row in tables:
        row["effective_rank_delta_vs_bf16"] = (
            row["effective_rank"] - baseline[row["seq_len"], row["layer"]]
        )
    return {"task": "COLAB-ARC-FFN-ROUTING-PROBE-1", "dry_run": args.dry_run,
            "checkpoint": "dummy" if args.dry_run else args.checkpoint,
            "prompt_count": len(tokens), "layers": layers, "seq_lens": lengths,
            "precisions": list(PRECISIONS), "distance_bucket_labels": DISTANCE_BUCKETS,
            "distance_bucket_rule": "source zero is sink; otherwise local <=16, mid <=128, distant >128",
            "h_feature": "post-o_proj attention residual, before FFN normalization",
            "effective_rank_matrix": "per-prompt projected token values per head at full sequence length",
            "tables": tables}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checkpoint", default="Qwen/Qwen3-4B")
    parser.add_argument("--out-dir", type=Path, default=Path("routing_probe_output"))
    parser.add_argument("--out-tar", type=Path)
    args = parser.parse_args()
    receipt = run(args)
    out_tar = args.out_tar or args.out_dir / "routing_probe.tar.gz"
    export(receipt, args.out_dir, out_tar)
    print("[summary] " + json.dumps({
        "task": receipt["task"], "dry_run": args.dry_run, "layers": receipt["layers"],
        "seq_lens": receipt["seq_lens"], "precisions": receipt["precisions"],
        "table_rows": len(receipt["tables"]), "out_dir": str(args.out_dir),
        "out_tar": str(out_tar),
    }))


if __name__ == "__main__":
    main()
