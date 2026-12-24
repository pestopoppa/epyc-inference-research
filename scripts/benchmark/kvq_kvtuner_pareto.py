"""Offline causal attention replay. K/Q captures lack V, labels and downstream logits.

Use --dump-dir once per model or --synthetic for both test geometries.
Losses are local proxies, never teacher-forced answer loss or serving measurements.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from itertools import product

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.benchmark.kvq_kmean_sim import (  # noqa: E402
    discover_and_load_dump,
    generate_synthetic_kq_dataset,
    q4_0_quantize_dequantize,
)

BLOCK_BYTES = {"q4_0": 18, "q8_0": 34, "f16": 64}
LOW = ("q4_0", "q8_0")
PAIRS = tuple(product(BLOCK_BYTES, repeat=2))


def codecs(x):
    blocks = x.astype(np.float32).reshape(-1, 32)
    scale = np.max(np.abs(blocks), axis=1, keepdims=True) / 127
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
    codes = np.sign(blocks) * np.floor(np.abs(blocks * inv) + 0.5)
    # The reference oracle selects zero after evaluating both divide branches.
    with np.errstate(divide="ignore"):
        q4 = q4_0_quantize_dequantize(x).astype(float)
    return {
        "q4_0": q4,
        "q8_0": (codes * scale.astype(np.float16)).reshape(x.shape).astype(float),
        "f16": x.astype(np.float16).astype(float),
    }


def norm(x):
    return np.sqrt(np.sum(x * x, axis=(0, 2), keepdims=True))


def unit(x):
    return x / np.where(norm(x) > 0, norm(x), 1)


def center(x):
    return x - x.mean(axis=0, keepdims=True)


def directions(k, error, rng):
    """Match Frobenius norms independently per KV head over tokens and channels."""
    mu = unit(k.mean(axis=0, keepdims=True))
    parallel = (error * mu).sum(axis=-1, keepdims=True) * mu
    random = rng.standard_normal(k.shape)
    yield "remove_parallel", error - parallel
    # Fix both removed and surviving energy. A random orthogonal component
    # supplies the free direction on the intersection of the two spheres.
    axis = unit(error)
    orth = unit(random - axis * (axis * random).sum(axis=(0, 2), keepdims=True))
    removed = norm(parallel)
    cosine = np.minimum(1, removed / np.maximum(norm(error), 1e-30))
    yield "remove_random", error - removed * (axis * cosine + orth * np.sqrt(1 - cosine**2))
    actual = unit(center(error))
    control = unit(center(random))
    radius = norm(center(k)) * (norm(center(error)) > 0)
    for delta in (0.1, 0.25, 0.5):
        yield f"round_{delta}", actual * radius * delta
        yield f"random_{delta}", control * radius * delta


def replay(prompt, seed):
    """GQA with query rows sampled evenly to bound quadratic working memory."""
    rng = np.random.default_rng([seed, prompt.layer_id, prompt.prompt_id])
    k = prompt.k.astype(float)
    t, heads, dim = k.shape
    rows = np.linspace(0, t - 1, min(t, 64), dtype=int)
    q = prompt.q[rows].astype(float).transpose(1, 0, 2).reshape(heads, -1, len(rows), dim)
    future = np.arange(t) > rows[:, None]

    def logp(keys):
        z = q @ keys.transpose(1, 2, 0)[:, None] / np.sqrt(dim)
        z[..., future] = -np.inf
        z -= z.max(axis=-1, keepdims=True)
        return np.where(future, 0, z - np.log(np.exp(z).sum(axis=-1, keepdims=True)))

    teacher = logp(k)
    p = np.where(future, 0, np.exp(teacher))

    def kl(lp):
        return max(0.0, float((p * (teacher - lp)).sum(axis=-1).mean()))

    def output(probs, v):
        return probs @ v.transpose(1, 0, 2)[:, None]

    v = rng.standard_normal(k.shape).astype(np.float32)
    ref = output(p, v)
    values = codecs(v)
    metrics = {}
    for name, keys in codecs(prompt.k).items():
        lp = logp(keys)
        probs = np.where(future, 0, np.exp(lp))
        metrics[name] = kl(lp)
        for vn, val in values.items():
            diff = output(probs, val) - ref
            metrics[name, vn] = float(np.sum(diff**2) / np.sum(ref**2))
        if name in LOW:
            error = keys - k
            metrics[name, "delta"] = float(
                np.mean(norm(center(error)) / np.maximum(norm(center(k)), 1e-30))
            )
            for arm, noise in directions(k, error, rng):
                metrics[name, arm] = kl(logp(k + noise))
    return metrics


def frontier(points):
    """Minimize bytes and loss, keeping one deterministic policy per tie."""
    best = float("inf")
    for cost, loss, policy in sorted(points):
        if loss < best:
            yield cost, loss, policy
            best = loss


def search(profiles, epsilon=0.05):
    # Connected components of compatible profiles (DBSCAN min_samples=2,
    # retaining isolated layers as singleton groups).
    signatures = {
        i: tuple(pair for _, _, pair in frontier(points)) for i, points in profiles.items()
    }
    losses = {
        i: np.array([np.sqrt(loss) for _, loss, pair in points if pair in signatures[i]])
        for i, points in profiles.items()
    }
    remaining = set(profiles)
    clusters = []
    states = [(0, 0.0, ())]
    while remaining:
        group = [min(remaining)]
        remaining.remove(group[0])
        for i in group:
            for j in sorted(remaining):
                if (
                    signatures[i] == signatures[j]
                    and np.linalg.norm(losses[i] - losses[j]) <= epsilon
                ):
                    group.append(j)
                    remaining.remove(j)
        clusters.append(sorted(group))
        options = []
        for pair in signatures[group[0]]:
            points = [(b, e) for i in group for b, e, p in profiles[i] if p == pair]
            options.append((sum(b for b, _ in points), sum(e for _, e in points), pair))
        states = list(
            frontier(
                (b + c, e + d, policy + (pair,))
                for b, e, policy in states
                for c, d, pair in options
            )
        )
    return {
        "clusters": clusters,
        "epsilon": epsilon,
        "frontier": [
            {"bytes_per_token": b, "sum_output_nmse": e, "kv_by_cluster": policy}
            for b, e, policy in states
        ],
    }


def sweep(layers, seed):
    if not layers:
        raise ValueError("No usable attention layers")
    profiles, scores, coverage = {}, {}, {}
    for i, prompts in sorted(layers.items()):
        shape = prompts[0].k.shape[1:]
        if any(p.k.shape[1:] != shape or len(p.k) < 2 for p in prompts):
            raise ValueError("Need consistent KV geometry and at least two tokens")
        samples = [replay(p, seed) for p in prompts]
        m = {key: float(np.mean([s[key] for s in samples])) for key in samples[0]}
        scores[i] = m
        blocks = int(np.prod(shape)) // 32
        coverage[i] = dict(
            prompts=len(prompts),
            tokens=sum(len(p.k) for p in prompts),
            kv_heads=shape[0],
            head_dim=shape[1],
        )
        profiles[i] = [
            (blocks * (BLOCK_BYTES[k] + BLOCK_BYTES[v]), m[k, v], (k, v)) for k, v in PAIRS
        ]
    result = {"coverage": coverage, "kvtuner": search(profiles), "restore": {}}
    for typ in LOW:
        baseline = sum(m[typ] for m in scores.values())
        rows = []
        for i, m in scores.items():
            gain = m[typ] - m["f16"]
            rows.append(
                dict(
                    layer=i,
                    gain=gain,
                    restored_sum_kl=baseline - gain,
                    centered_delta=m[typ, "delta"],
                    baseline_kl=m[typ],
                    baseline_nmse=m[typ, typ],
                    restored_nmse=m["f16", typ],
                    arms_kl={arm: m[typ, arm] for arm in arm_names(m, typ)},
                    round_random_ratio={
                        d: m[typ, f"round_{d}"] / m[typ, f"random_{d}"]
                        if m[typ, f"random_{d}"]
                        else None
                        for d in (0.1, 0.25, 0.5)
                    },
                )
            )
        rows.sort(key=lambda r: (-r["gain"], r["layer"]))
        result["restore"][typ] = dict(
            baseline_sum_kl=baseline,
            by_gain=rows,
            reconstruction_order=[
                r["layer"] for r in sorted(rows, key=lambda r: -r["centered_delta"])
            ],
        )
    return result


def arm_names(metrics, typ):
    return [
        k[1]
        for k in metrics
        if isinstance(k, tuple) and k[0] == typ and k[1] not in BLOCK_BYTES and k[1] != "delta"
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dump-dir", action="append", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = {}
    if args.synthetic:
        for name, ids in [("dense", (0, 1, 2, 3)), ("hybrid", (3, 7, 11, 15))]:
            layers = generate_synthetic_kq_dataset(
                seed=args.seed + ids[0],
                layer_ids=ids,
                n_prompts=32,
                seq_len=32,
                n_head_q=4,
                n_head_kv=2,
                head_dim=64,
                layer3_outlier_scale=5.0,
            )
            runs[name] = sweep(layers, args.seed)
    else:
        env = os.getenv("LLAMA_DUMP_POST_ROPE_KQ_DIR")
        paths = args.dump_dir or ([Path(env)] if env else [])
        if not paths:
            parser.error("Provide --dump-dir, LLAMA_DUMP_POST_ROPE_KQ_DIR or --synthetic")
        for path in paths:
            runs[str(path)] = sweep(discover_and_load_dump(path, min_tokens=2), args.seed)
    receipt = dict(
        seed=args.seed,
        synthetic_kq=args.synthetic,
        first_attention_outlier_scale=5.0 if args.synthetic else None,
        runs=runs,
        objective="prompt mean causal attention KL in nats, summed over captured layers",
        kvtuner_proxy="seeded Gaussian V matching K geometry, block payload only",
        m5="unresolved: no answer logits, real V or backend measurements",
    )
    raw = json.dumps(receipt, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(raw)
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
