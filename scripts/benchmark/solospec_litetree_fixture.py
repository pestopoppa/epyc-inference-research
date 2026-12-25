"""FP32 CPU reference for SoloSpec's learned none class and fixture boundary policy.

Equations follow NVIDIA's MIT-licensed pytorch/solospec/litetree_kernels.py
at da016f3991ee90392d6876de5abee8eaa7bd7219.
"""
import json
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, dequantize

HEAD_DIR = Path("/mnt/raid0/llm/tmp/solospec_27b")
TARGET = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")


def load_head(path):
    reader = GGUFReader(path / "litetree_head.gguf")
    arch = reader.get_field("general.architecture").contents()
    if arch != "solospec-litetree":
        raise ValueError(f"Unexpected head architecture {arch}")
    config = json.loads((path / "litetree/config.json").read_text())
    for name, value in config.items():
        np.testing.assert_allclose(reader.get_field(f"{arch}.{name}").contents(), value)
    if any(t.tensor_type != GGMLQuantizationType.F32 for t in reader.tensors):
        raise ValueError("Expected the original FP32 tensors")
    return config, {t.name: t.data for t in reader.tensors}


def normalize(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def layer_norm(x):
    return normalize(x - x.mean(axis=-1, keepdims=True))


def ranks(tokens, candidates, k):
    return np.where(tokens[:, None] == candidates[None, :], np.arange(len(candidates)), k).min(
        axis=1, initial=k
    )


def forward(w, ids, lp, root, hidden, embeddings):
    """Return candidate and none probabilities for every row and predecessor slot."""
    depth, k = ids.shape
    projected = layer_norm(normalize(hidden) @ w["Wh.weight"].T)
    hidden_features = projected @ w["Wm.weight"].T
    mixed = projected @ w["M.weight"].T
    emb = normalize(embeddings)
    child = emb @ w["Wv.weight"].T
    parent = layer_norm(emb @ w["Wu.weight"].T)
    unary = (emb @ w["w.weight"].T).ravel()
    context, slot, log_p, rank, h = np.split(
        w["mlp.0.weight"], np.cumsum([2 * k + 1 + depth, k + 1, 1, k + 1]), axis=1
    )
    q_next, q_prev = np.split(w["q.weight"].ravel(), 2)
    result = []
    for j in range(depth):
        current = ids[j]
        prev = ids[j - 1] if j else ids[0, :0]
        following = ids[j + 1] if j + 1 < depth else ids[0, :0]
        parent_ids = np.append(prev, root) if j else np.full(k + 1, root)
        prev_lp = lp[j - 1] if j else np.zeros_like(lp[j])
        parent_lp = np.append(prev_lp, np.float32(0))
        none = np.log(np.maximum(1 - np.exp(lp[j]).sum(), np.float32(1e-6)))
        row = np.concatenate((lp[j], prev_lp, [none], np.eye(depth, dtype=lp.dtype)[j]))
        pin = ranks(parent_ids, current, k)
        pre = (context @ row + w["mlp.0.bias"] + h @ hidden_features[j]
               + slot.T + parent_lp[:, None] * log_p.T + rank[:, pin].T)
        out = (pre / (1 + np.exp(-pre))) @ w["mlp.2.weight"].T + w["mlp.2.bias"]
        pair = (parent[parent_ids] * (w["g"][j] + mixed[j]) + w["gh"][j] * projected[j])
        scores = (
            np.exp(w["log_a"][j] + out[:, k + 1, None]) * lp[j] + out[:, :k] + w["T"][j]
            + unary[current] + q_next[ranks(current, following, k)] + q_prev[ranks(current, prev, k)]
            + w["eq"][j] * (parent_ids[:, None] == current)
            + (pair @ child[current].T) / np.float32(np.sqrt(pair.shape[-1]))
        )
        logits = np.column_stack((scores, none + w["bn"][j] + out[:, k]))
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        result.append(prob / prob.sum(axis=1, keepdims=True))
    return np.stack(result)


def fixture(head_dir=HEAD_DIR, target=TARGET, seed=4053):
    """Use seeded probe rows from a local Q8 target's real embedding table."""
    config, weights = load_head(head_dir)
    reader = GGUFReader(target)
    table = next(t for t in reader.tensors if t.name == "token_embd.weight")
    tokens = reader.get_field("tokenizer.ggml.tokens")
    special = {}
    for idx in range(table.data.shape[0] - 400, table.data.shape[0]):
        name = tokens.parts[tokens.data[idx]].tobytes()
        if name in {b"<|endoftext|>", b"<|im_end|>", b"<|fim_pad|>"}:
            special[name.decode()] = idx
    if len(special) != 3:
        raise ValueError("Expected Qwen EOS and FIM mask tokens")
    depth, k = config["depth"], config["K"]
    rng = np.random.default_rng(seed)
    vocabulary = np.concatenate((rng.choice(4096, 2 * k, replace=False), list(special.values())))
    ids = np.stack([rng.choice(len(vocabulary), k, replace=False) for _ in range(depth)])
    ids[0, :3] = np.arange(2 * k, 2 * k + 3)
    # Force each boundary token into the root row once.
    ids[0, 3:] = rng.choice(2 * k, k - 3, replace=False)
    hidden = dequantize(table.data[rng.choice(4096, depth, replace=False)], table.tensor_type)
    embeddings = dequantize(table.data[vocabulary], table.tensor_type)
    lp = np.log(np.sort(rng.dirichlet(np.ones(k + 1), depth)[:, :k], axis=1)[:, ::-1])
    prob = forward(weights, ids, lp.astype(np.float32), 0, hidden, embeddings)
    return prob, vocabulary[ids], special, config, weights


def gate(tokens, eos_ids, control_ids, limit):
    """Apply the fixture's shared output gate to target-verified or control tokens."""
    emitted = []
    for token in tokens[:limit]:
        if token in eos_ids:
            return emitted, "eos"
        if token in control_ids:
            return emitted, "control"
        emitted.append(token)
    return emitted, "limit"


def sample_root(prob, ids, seed):
    """Draw from the root categorical distribution, with None as its own class."""
    p = prob[0, -1].astype(np.float64)
    index = np.random.default_rng(seed).choice(len(p), p=p / p.sum())
    return int(ids[0, index]) if index < ids.shape[1] else None
