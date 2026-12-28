#!/mnt/raid0/llm/venvs/pixrenderer-rocm62/bin/python
"""Synthetic MI210 QSA screen and CPU replay for KV-STRIDEKV-S2-QSA-DS41F-1."""

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

GATE_MIN_SPEEDUP = 0.05
GATE_MAX_KLD_REGRESSION = 0.0
TRACE_DIR = Path("/mnt/raid0/llm/tmp/qsa_topk_traces_20261212")
LAYERS = tuple(range(3, 40, 4))
TRACE_SHA256 = {
    32768: "c723c58329b6c5aef4a6956e4eefe70e8c356f2e43a2121f5129b296145a864c",
    131072: "e553dbb667a790cf516403e70ca0d378e7b7776980f367ddf8fe5c668e1c8d8c",
}


def stride_schedule(steps, s):
    if s < 1:
        raise ValueError("stride must be positive")
    return [t % s == 0 for t in range(steps)]


def gate(speedup, kld_delta):
    speedup_ok = speedup >= GATE_MIN_SPEEDUP
    kld_ok = kld_delta <= GATE_MAX_KLD_REGRESSION
    return {"speedup_ok": speedup_ok, "kld_ok": kld_ok, "pass": speedup_ok and kld_ok}


def make_workload(b, n, d, steps, seed, device, shared_prefix=False):
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal((n, d), dtype=np.float32)
    values = rng.standard_normal((n, d), dtype=np.float32)
    projection = rng.standard_normal((d, 512), dtype=np.float32)

    def innovation():
        rows = rng.standard_normal((b, d), dtype=np.float32)
        if shared_prefix:
            prefix = rng.standard_normal((1, d), dtype=np.float32)
            return math.sqrt(0.9) * prefix + math.sqrt(0.1) * rows
        return rows

    rho, noise = (0.985, math.sqrt(1 - 0.985**2)) if shared_prefix else (0.90, 0.44)
    q = innovation()
    queries = []
    for _ in range(steps):
        q = rho * q + noise * innovation()
        queries.append(q)
    return tuple(
        torch.from_numpy(array).to(device)
        for array in (keys, values, projection, np.stack(queries))
    )


def append_recent(selected, recent_indices, n):
    """Fixed-width union with a mask for recent cells already selected."""
    recent_indices = recent_indices.expand(selected.shape[0], -1)
    # Map top-k indices into recent slots. Extra slot absorbs non-recent indices.
    width = recent_indices.shape[-1]
    slots = (selected - (n - width)).remainder(n).clamp_max(width)
    seen = torch.zeros(
        (selected.shape[0], width + 1), dtype=torch.bool, device=selected.device
    )
    seen.scatter_(1, slots, True)
    indices = torch.cat((selected, recent_indices), dim=1)
    valid = torch.cat((torch.ones_like(selected, dtype=torch.bool), ~seen[:, :width]), dim=1)
    return indices, valid


def retrieve(q, keys, k):
    indices = (q @ keys.T).topk(k, dim=-1, sorted=False).indices
    return indices.sort(dim=-1).values


def run(workload, k, recent, s, mode, collect=False):
    keys, values, projection, queries = workload
    steps, b, d = queries.shape
    n = len(keys)
    recent_indices = torch.arange(max(0, n - recent), n, device=keys.device)
    shared = mode == "batch_shared" and s > 1
    schedule = [True] * steps if mode == "stock" else stride_schedule(steps, s)
    tokens, windows = [], []
    for refresh, q in zip(schedule, queries):
        if refresh:
            retrieval_query = q.mean(dim=0, keepdim=True) if shared else q
            selected = retrieve(retrieval_query, keys, k)
        indices, valid = append_recent(selected.expand(b, -1), recent_indices, n)
        logits = torch.bmm(keys[indices], q.unsqueeze(-1)).squeeze(-1) / math.sqrt(d)
        p = logits.masked_fill(~valid, -torch.inf).softmax(dim=-1)
        output = torch.bmm(p.unsqueeze(1), values[indices]).squeeze(1)
        tokens.append((output @ projection).argmax(dim=-1))
        if collect:
            windows.append((indices, valid, p))
    return torch.stack(tokens), windows


def md5_tokens(tokens):
    return hashlib.md5(tokens.cpu().numpy().astype(np.int64, copy=False).tobytes()).hexdigest()


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def paired_timings(stock, mod, device):
    paths = (stock, mod)
    for _ in range(3):
        for path in paths:
            path()
    timings = [[], []]
    for _ in range(3):
        for i in (0, 1, 1, 0):
            synchronize(device)
            start = time.perf_counter()
            paths[i]()
            synchronize(device)
            timings[i].append(time.perf_counter() - start)
    return tuple(float(np.mean(samples)) for samples in timings)


def compare(workload, stock, mod, k):
    keys, _, _, queries = workload
    stats = []
    for q, stock_window, mod_window in zip(queries, stock, mod):
        scores = q @ keys.T
        truth = scores.topk(k, dim=-1, sorted=False).indices
        dense = (scores / math.sqrt(q.shape[-1])).softmax(dim=-1)
        step_stats = []
        for indices, valid, p in (stock_window, mod_window):
            # Masked tail slots repeat top-k indices. Add zero for those slots.
            included = torch.zeros_like(dense).scatter_add_(1, indices, valid.to(dense.dtype))
            sparse = torch.zeros_like(dense).scatter_add_(1, indices, p)
            sparse = sparse + (1 - included) * 1e-12
            sparse = sparse / sparse.sum(dim=-1, keepdim=True)
            kld = (dense * ((dense + 1e-30).log() - sparse.log())).sum(dim=-1)
            recall = included.gather(1, truth).mean(dim=-1)
            step_stats.extend((kld.mean(), recall.mean()))
        stats.append(torch.stack(step_stats))
    return torch.stack(stats).mean(dim=0).tolist()


def screen(workload, k, recent, mode, regime, device):
    keys, _, _, queries = workload
    steps, b, d = queries.shape
    n = len(keys)

    def stock():
        return run(workload, k, recent, 1, "stock")

    def mod():
        return run(workload, k, recent, 2, mode)

    wall_stock, wall_mod = paired_timings(stock, mod, device)
    stock_tokens, stock_windows = run(workload, k, recent, 1, "stock", collect=True)
    mod_tokens, mod_windows = run(workload, k, recent, 2, mode, collect=True)
    kld_stock, recall_stock, kld_mod, recall_mod = compare(
        workload, stock_windows, mod_windows, k
    )
    md5_stock, md5_mod = md5_tokens(stock_tokens), md5_tokens(mod_tokens)
    stock_ops = steps * b
    mod_ops = sum(stride_schedule(steps, 2)) * (1 if mode == "batch_shared" else b)
    speedup = wall_stock / wall_mod - 1
    kld_delta = kld_mod - kld_stock
    return {
        "B": b, "N": n, "s": 2, "steps": steps, "mode": mode, "regime": regime,
        "wall_stock_s": wall_stock, "wall_mod_s": wall_mod,
        "wall_stock_ms": wall_stock * 1000, "wall_mod_ms": wall_mod * 1000,
        "speedup": speedup,
        "flops_stock": 2 * n * d * stock_ops, "flops_mod": 2 * n * d * mod_ops,
        "flop_saved_frac": 1 - mod_ops / stock_ops,
        "selection_ops_saved": stock_ops - mod_ops,
        "kld_stock": kld_stock, "kld_mod": kld_mod, "kld_delta": kld_delta,
        "recall_stock": recall_stock, "recall_mod": recall_mod,
        "recall_delta": recall_mod - recall_stock,
        "md5_stock": md5_stock, "md5_mod": md5_mod, "md5_equal": md5_stock == md5_mod,
        "gate": gate(speedup, kld_delta),
    }


def trace_path(depth):
    return TRACE_DIR / f"qwen4_q4km_d{depth}_n64_topk.bin"


def parse_trace(data):
    """Yield little-endian layer IDs and cell arrays in capture order."""
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError(f"truncated trace header at byte {offset}")
        layer, count = struct.unpack_from("<ii", data, offset)
        offset += 8
        if count <= 0 or count > (len(data) - offset) // 4:
            raise ValueError(f"invalid index count {count} at byte {offset - 8}")
        indices = np.frombuffer(data, dtype="<i4", count=count, offset=offset)
        offset += count * 4
        yield layer, indices


def replay_trace(depth, step_limit=None):
    data = trace_path(depth).read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != TRACE_SHA256[depth]:
        raise ValueError(f"{depth}: trace SHA-256 mismatch ({sha256})")
    records = list(parse_trace(data))
    if len(records) != 63 * len(LAYERS):
        raise ValueError(f"{depth}: unexpected trace record count {len(records)}")
    steps = []
    for offset in range(0, len(records), len(LAYERS)):
        frame = records[offset:offset + len(LAYERS)]
        if tuple(layer for layer, _ in frame) != LAYERS:
            raise ValueError(f"{depth}: unexpected layer order at record {offset}")
        newest = max(int(idx.max()) for _, idx in frame)
        if steps and newest != steps[-1][0] + 1:
            raise ValueError(f"{depth}: non-consecutive newest cell at record {offset}")
        steps.append((newest, {layer: set(idx.tolist()) for layer, idx in frame}))
    results = {}
    steps = steps[:step_limit]
    for s in (1, 2, 4):
        samples = {layer: [] for layer in LAYERS}
        for t, (newest, truth) in enumerate(steps):
            if t % s == 0:
                selected = truth
                if s > 1:
                    continue
            recent = set(range(max(0, newest - 127), newest + 1))
            for layer in LAYERS:
                samples[layer].append(
                    len((selected[layer] | recent) & truth[layer]) / len(truth[layer])
                )
        means = {str(layer): float(np.mean(values)) for layer, values in samples.items()}
        results[f"s{s}"] = {
            "evaluated_steps": len(samples[LAYERS[0]]),
            "layer_recall": means,
            "mean_recall": float(np.mean(list(means.values()))),
            "min_layer_recall": min(means.values()),
            "max_layer_recall": max(means.values()),
        }
    return {"N": depth, "sha256": sha256, "steps": len(steps), **results}


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--bench-mi210", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    device = "cpu" if args.dry_run else "cuda"
    if args.dry_run:
        torch.set_num_threads(1)
        batches, depths = (1, 4), (4096,)
        d, steps, k, recent = 32, 6, 256, 64
    else:
        props = torch.cuda.get_device_properties(0)
        if props.gcnArchName.split(":")[0] != "gfx90a":
            parser.error(f"MI210 gfx90a required, found {props.name} ({props.gcnArchName})")
        batches, depths = (1, 4, 8, 16), (32768, 131072)
        d, steps, k, recent = 128, 16, 2048, 128

    out = {"exactness_s1": [], "s2": [], "trace_replay": []}
    print("B      N  regime         mode           stock ms    mod ms   speedup   KL delta   gate")
    for n in depths:
        for b in batches:
            hashes = {}
            for regime in ("ar1", "shared_prefix"):
                workload = make_workload(b, n, d, steps, args.seed, device, regime == "shared_prefix")
                stock, _ = run(workload, k, recent, 1, "stock")
                stride, _ = run(workload, k, recent, 1, "batch_shared")
                synchronize(device)
                stock_hash, stride_hash = md5_tokens(stock), md5_tokens(stride)
                hashes[regime] = {
                    "md5_stock": stock_hash, "md5_mod": stride_hash,
                    "md5_equal": stock_hash == stride_hash and torch.equal(stock, stride),
                }
                for mode in ("batch_shared", "per_row"):
                    row = screen(workload, k, recent, mode, regime, device)
                    out["s2"].append(row)
                    print(
                        f"{b:2} {n:6}  {regime:13}  {mode:12}  {row['wall_stock_ms']:9.3f}"
                        f" {row['wall_mod_ms']:9.3f} {row['speedup']:9.2%}"
                        f" {row['kld_delta']:10.5f}   {row['gate']['pass']}"
                    )
                del workload
            out["exactness_s1"].append({
                "B": b, "N": n, "md5": hashes["ar1"]["md5_mod"],
                "md5_equal": all(result["md5_equal"] for result in hashes.values()),
                "regimes": hashes,
            })

    trace_ok = True
    for depth in TRACE_SHA256:
        if args.dry_run and not trace_path(depth).exists():
            out["trace_replay"].append({"N": depth, "status": "missing_optional"})
            print(f"Trace {depth}: missing (optional in dry-run)")
            continue
        try:
            replay = replay_trace(depth, 8 if args.dry_run else None)
        except (OSError, ValueError) as exc:
            trace_ok = False
            out["trace_replay"].append({"N": depth, "error": str(exc)})
            print(f"Trace {depth}: {exc}")
            continue
        out["trace_replay"].append(replay)
        print(
            f"Trace {depth} ({replay['steps']} steps): "
            + " ".join(f"{s}={replay[s]['mean_recall']:.4f}" for s in ("s1", "s2", "s4"))
        )
    exact = sum(row["md5_equal"] for row in out["exactness_s1"])
    print(f"s=1 exactness: {exact}/{len(out['exactness_s1'])}")
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return int(not trace_ok or exact != len(out["exactness_s1"]))


if __name__ == "__main__":
    raise SystemExit(main())
