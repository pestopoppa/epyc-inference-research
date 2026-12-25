#!/usr/bin/env python3
"""CPU-only reference algorithms and inventory for the QSA offline screen."""
import argparse
import json
from pathlib import Path

import numpy as np


def scores(q, keys, weights):
    return np.maximum(np.asarray(keys) @ np.asarray(q).T, 0) @ np.asarray(weights)


def lease_certificate(q0, q1, keys, w0, w1, selected):
    """Strict certificate for a frozen prefix; ties are conservatively rejected."""
    keys, q0, q1 = map(lambda x: np.asarray(x, dtype=np.float64), (keys, q0, q1))
    w0, w1 = np.asarray(w0, dtype=np.float64), np.asarray(w1, dtype=np.float64)
    selected = np.asarray(selected, dtype=int)
    if len(selected) == 0 or len(np.unique(selected)) != len(selected):
        raise ValueError("selected must be nonempty and unique")
    anchor = scores(q0, keys, w0)
    current = scores(q1, keys, w1)
    # Product difference: w1*(relu(q1.k)-relu(q0.k)) + (w1-w0)*relu(q0.k).
    drift = np.linalg.norm(q1 - q0, axis=1)
    upper = anchor + np.linalg.norm(keys, axis=1) * (np.abs(w1) @ drift)
    upper += np.maximum(keys @ q0.T, 0) @ np.abs(w1 - w0)
    omitted = np.ones(len(keys), dtype=bool)
    omitted[selected] = False
    threshold = float(np.min(current[selected]))
    envelope = float(np.max(upper[omitted])) if omitted.any() else float('-inf')
    return bool(envelope < threshold), envelope, threshold


def lease_fraction(certificates):
    values = list(certificates)
    if not values:
        return {'fraction': None, 'verdict': 'BLOCKED_NO_STEPS'}
    fraction = sum(values) / len(values)
    return {'fraction': fraction, 'verdict': 'DROP' if fraction < 0.30 else 'GO'}


def page_bounds(query, keys, page_size, mask):
    query, keys, mask = np.asarray(query), np.asarray(keys), np.asarray(mask, dtype=bool)
    if page_size <= 0 or len(keys) != len(mask):
        raise ValueError('invalid page size or mask')
    result = []
    for start in range(0, len(keys), page_size):
        page = keys[start:start + page_size][mask[start:start + page_size]]
        result.append(float(np.maximum(query * page.min(axis=0), query * page.max(axis=0)).sum()) if len(page) else float('-inf'))
    return np.asarray(result)


def screen(query, keys, values, qsa_scores, lsa_scores, page_size, budget, mask,
           sink=0, window=0, bytes_per_token=None, metadata_bytes_per_scalar=4):
    """Compare selectors under a common retrieved-token cap; report actual traffic."""
    query, keys, values = map(np.asarray, (query, keys, values))
    mask = np.asarray(mask, dtype=bool)
    n = len(keys)
    if len(mask) != n or not mask.any() or budget <= 0 or page_size <= 0:
        raise ValueError('invalid mask or budget')
    valid = np.flatnonzero(mask)
    mandatory = set(valid[valid < sink]) | set(valid[valid >= max(0, valid[-1] + 1 - window)])
    if len(mandatory) > budget:
        raise ValueError('mandatory tokens exceed budget')
    dense_scores = keys @ query
    def rank(a):
        return sorted(valid, key=lambda i: (-a[i], i))
    target = set(rank(dense_scores)[:min(budget, len(valid))])
    bounds = page_bounds(query, keys, page_size, mask)
    pages = sorted(range(len(bounds)), key=lambda p: (-bounds[p], p))
    chosen_pages = {int(i) // page_size for i in mandatory}
    def page_tokens(p):
        return set(valid[(valid >= p * page_size) & (valid < (p + 1) * page_size)])
    selected = set().union(*(page_tokens(p) for p in chosen_pages)) if chosen_pages else set()
    if len(selected) > budget:
        raise ValueError('mandatory page overfetch exceeds budget')
    for p in pages:
        tokens = page_tokens(p)
        if tokens and len(selected | tokens) <= budget:
            selected |= tokens
            chosen_pages.add(p)
    def token_select(a):
        picked = set(mandatory)
        for i in rank(np.asarray(a)):
            if len(picked) >= min(budget, len(valid)):
                break
            picked.add(int(i))
        return picked
    def attention(indices):
        ids = np.array(sorted(indices), dtype=int)
        logits = dense_scores[ids]
        weights = np.exp(logits - logits.max())
        return weights @ values[ids] / weights.sum()
    dense = attention(valid)
    logits = dense_scores[valid]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    token_bytes = bytes_per_token if bytes_per_token is not None else keys.shape[1] * keys.dtype.itemsize + values.shape[1] * values.dtype.itemsize
    table = {}
    for name, ids in [('dense', set(valid)), ('qsa', token_select(qsa_scores)), ('lsa', token_select(lsa_scores)), ('quest', selected)]:
        out = attention(ids)
        denom = np.linalg.norm(out) * np.linalg.norm(dense)
        table[name] = {'selected_tokens': sorted(map(int, ids)), 'retrieved_tokens': len(ids),
                       'kv_bytes': len(ids) * int(token_bytes),
                       'metadata_bytes': int(len(bounds) * 2 * keys.shape[1] * metadata_bytes_per_scalar) if name == 'quest' else None,
                       'topk_recall': len(ids & target) / len(target),
                       'attention_mass_recall': float(sum(probs[j] for j, i in enumerate(valid) if i in ids)),
                       'output_l2_error': float(np.linalg.norm(out - dense)),
                       'output_cosine_error': float(1 - np.dot(out, dense) / denom) if denom else None}
    table['quest']['selected_pages'] = sorted(chosen_pages)
    return table


def inventory(root):
    files = []
    for path in sorted(root.glob('*')):
        if path.suffix != '.bin':
            continue
        raw = np.fromfile(path, dtype='<i4')
        item = {'file': path.name, 'bytes': path.stat().st_size, 'fields': ['layer:int32', 'k:int32', 'selected_cell_ids:int32[k]']}
        if len(raw) % 2053 == 0:
            rows = raw.reshape(-1, 2053)
            item.update(records=len(rows), k_values=sorted(map(int, np.unique(rows[:, 1]))), layers=sorted(map(int, np.unique(rows[:, 0]))))
        files.append(item)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=Path('/mnt/raid0/llm/tmp/qsa_topk_traces_20261212'))
    parser.add_argument('--output', type=Path, default=Path('data/intake-20261216/qsa_lease_quest_offline_screen_20261216.json'))
    args = parser.parse_args()
    if not args.traces.is_dir():
        parser.error('trace directory does not exist')
    receipt = {'schema': 'epyc.qsa_lease_quest_offline_screen.v1', 'verdict': 'PARTIAL_BLOCKED',
               'DATA_COVERAGE': {'trace_directory': str(args.traces), 'files': inventory(args.traces),
                   'interpretation': 'Selected IDs only; no scores or vectors. Existing stage0 simulation is synthetic; roofline is analytical.',
                   'lease': {str(n): {'status': 'BLOCKED_MISSING_TENSORS', 'certified_fraction': None,
                       'missing': ['per-step indexer Q_ind and w', 'frozen K_ind for all eligible keys', 'causal mask and appended-key identity'],
                       'trace_present': n == 32768} for n in (32768, 262144, 720896)},
                   'quest': {'status': 'BLOCKED_MISSING_TENSORS', 'missing': ['full attention Q, K, V per query', 'causal masks and token positions', 'QSA and LSA per-token scores or selections', 'key/value precision and byte accounting', 'prompt/context split']},
                   'other_trace_depth': 131072},
               'notes': ['704K means 720896 tokens.', 'No synthetic results are model telemetry.', 'No real certified fraction or attention quality can be inferred from selected IDs.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')


DEPTHS = (32768, 262144, 720896)
LAYERS = tuple(range(3, 40, 4))
ATTN = (3, 15, 27, 39)
BUDGETS = (1024, 2048, 4096)
PAGES = (16, 32, 64)
WEIGHTS = np.ones(4, dtype="<f4")  # GGML SUM_ROWS after ReLU, no learned w
KV_BYTES = 8 * (34 + 18)


def read_tensor(root, step, name, layer, dtype="<f4"):
    return np.fromfile(root / f"{step}_{name}-{layer}.bin", dtype)


def ranked(a, k):
    """Stable descending top-k, including exact threshold ties."""
    cut = np.partition(a, len(a) - k)[-k]
    above = np.flatnonzero(a > cut)
    ids = np.r_[above, np.flatnonzero(a == cut)[: k - len(above)]]
    return ids[np.lexsort((ids, -a[ids]))]


def index_trace(root, layer):
    depth = int(root.name)
    keys = np.empty((depth // 4 + 4, 128), np.float32)
    rows = []
    for step in range(16):
        n = depth + step + 1
        blocks = n // 4
        start = (n - 1) // 4 if step else 0
        keys[start : (n + 3) // 4] = read_tensor(
            root, step, "indexer_k", layer
        ).reshape((n + 3) // 4 - start, 128)
        q = read_tensor(root, step, "indexer_q", layer).reshape(4, 128)
        live = read_tensor(root, step, "indexer_score", layer)[:blocks]
        tokens = read_tensor(root, step, "indexer_score_tokens", layer)
        ids = read_tensor(root, step, "indexer_top_k", layer, "<i4").reshape(2051)
        raw = scores(q, keys[:blocks], WEIGHTS)
        np.testing.assert_allclose(raw, live, atol=0.001, rtol=0.0001)
        np.testing.assert_array_equal(tokens[: 4 * blocks], live.repeat(4))
        if not (
            np.all(tokens[4 * blocks : n] >= 1e9)
            and np.isneginf(tokens[n:]).all()
            and len(np.unique(ids)) == 2051
            and ids.min() >= 0
            and ids.max() < n
        ):
            raise ValueError("invalid causal tail or cell IDs")
        replay = np.r_[raw.repeat(4), np.full(n % 4, 1e9)]
        match = float(np.isin(ranked(replay, 2051), ids).mean())
        if match < 0.99 or tokens[ids].min() != np.partition(tokens[:n], -2051)[-2051]:
            raise ValueError(f"live selection mismatch {layer=} {step=} {match=}")
        rows.append((q, ids, ranked(live, 512), match, float(abs(raw - live).max())))
    return keys, rows


def summary(pairs):
    result = lease_fraction(x["certified"] for x in pairs)
    result["pairs"] = len(pairs)
    for field in ("margin", "query_drift", "weight_drift", "jaccard"):
        result[field] = dict(
            zip(
                ("median", "p90"),
                np.percentile([x[field] for x in pairs], [50, 90]).tolist(),
                strict=True,
            )
        )
    return result


def lease_layer(keys, rows, depth):
    pairs = []
    for i, (q, ids, selected, _, _) in enumerate(rows):
        frozen = keys[: (depth + i + 1) // 4].astype(float)
        for lag in (1, 2, 4):
            if i + lag >= len(rows):
                continue
            q1, ids1 = rows[i + lag][:2]
            ok, upper, threshold = lease_certificate(
                q, q1, frozen, WEIGHTS, WEIGHTS, selected
            )
            common = len(np.intersect1d(ids, ids1))
            pairs.append(
                {
                    "step": i,
                    "lag": lag,
                    "certified": ok,
                    "envelope": upper,
                    "threshold": threshold,
                    "margin": upper - threshold,
                    "query_drift": float(np.linalg.norm(q1 - q)),
                    "weight_drift": 0.0,
                    "jaccard": common / (len(ids) + len(ids1) - common),
                }
            )
    return pairs


def dequant(data, kind):
    """ggml q8_0 and q4_0 blocks. Low nibbles precede high nibbles."""
    b = data.reshape(-1, 34 if kind == "K" else 18)
    scale = b[:, :2].copy().view("<f2").astype("f")
    x = b[:, 2:]
    if kind == "K":
        x = x.view("i1")
    else:
        x = np.concatenate((x & 15, x >> 4), axis=1).astype("i1") - 8
    return (scale * x).reshape(-1, 256)


def cache_head(root, layer, kind, head):
    width = 272 if kind == "K" else 144
    chunks = [
        read_tensor(root, i, "lease_" + kind, layer, "u1").reshape(
            int(root.name) + 1 if i == 0 else 1, 2, width
        )[:, head]
        for i in range(16)
    ]
    return dequant(np.concatenate(chunks), kind)


def live_screen(query, keys, values, qsa, budgets=BUDGETS, pages=PAGES):
    """Vectorized screen for a contiguous causal prefix, LSA = full K.
    Reuse logits, extrema and stable ranks across budgets. The final partial
    page is mandatory, so every remaining page has the same cost.
    """
    n = len(keys)
    logits = keys @ query
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    dense = probs @ values
    fixed = np.r_[:4, n - 128 : n]
    limit = max(budgets)
    target = ranked(logits, limit)
    orders = {}
    for method, arr in [("qsa", qsa), ("lsa", logits)]:
        other = arr.copy()
        other[fixed] = -np.inf
        orders[method] = ranked(other, limit - len(fixed))

    def metrics(ids, truth, metadata):
        if ids is None:
            return {
                "retrieved_tokens": n,
                "kv_bytes": n * KV_BYTES,
                "metadata_bytes": 0,
                "topk_recall": 1.0,
                "attention_mass_recall": 1.0,
                "output_l2_error": 0.0,
                "output_cosine_error": 0.0,
            }
        ids = np.sort(ids)
        w = np.exp(logits[ids] - logits[ids].max())
        out = w @ values[ids] / w.sum()
        denom = np.linalg.norm(out) * np.linalg.norm(dense)
        return {
            "retrieved_tokens": len(ids),
            "kv_bytes": len(ids) * KV_BYTES,
            "metadata_bytes": metadata,
            "topk_recall": len(np.intersect1d(ids, truth)) / len(truth),
            "attention_mass_recall": float(probs[ids].sum(dtype=float)),
            "output_l2_error": float(np.linalg.norm(out - dense)),
            "output_cosine_error": float(1 - np.dot(out, dense) / denom),
        }

    for p in pages:
        end = n // p * p
        full = keys[:end].reshape(-1, p, keys.shape[1])
        lo, hi = full.min(axis=1), full.max(axis=1)
        if end < n:
            lo = np.vstack((lo, keys[end:].min(axis=0)))
            hi = np.vstack((hi, keys[end:].max(axis=0)))
        bounds = np.maximum(lo * query, hi * query).sum(axis=1)
        mandatory = np.unique(fixed // p)
        must = (mandatory[:, None] * p + np.arange(p)).ravel()
        must = must[must < n]
        bounds[mandatory] = -np.inf
        order = ranked(bounds, limit // p)
        for budget in budgets:
            truth = target[:budget]
            selected = order[: (budget - len(must)) // p]
            ids = np.r_[must, (selected[:, None] * p + np.arange(p)).ravel()]
            row = {
                "dense": metrics(None, truth, 0),
                "quest": metrics(ids, truth, len(bounds) * 2 * 256 * 4),
            }
            for name, picks in orders.items():
                meta = ((n + 3) // 4) * 128 * 4 if name == "qsa" else n * 272
                row[name] = metrics(
                    np.r_[fixed, picks[: budget - len(fixed)]], truth, meta
                )
            yield p, budget, row


def attention_layer(root, layer):
    for head in (0, 8):
        k, v = (cache_head(root, layer, name, head // 8) for name in ("K", "V"))
        if not (np.isfinite(k).all() and np.isfinite(v).all()):
            raise ValueError("nonfinite cache")
        for step in (0, 7, 15):
            n = int(root.name) + step + 1
            q = read_tensor(root, step, "lease_Q", layer).reshape(16, 256)[head] / 16
            qsa = read_tensor(root, step, "indexer_score_tokens", layer)[:n]
            for p, budget, table in live_screen(q, k[:n], v[:n], qsa):
                if (int(root.name), layer, head, step, p, budget) == (
                    32768,
                    3,
                    0,
                    0,
                    32,
                    2048,
                ):
                    ref = screen(
                        q,
                        k[:n],
                        v[:n],
                        qsa,
                        k[:n] @ q,
                        p,
                        budget,
                        np.ones(n, bool),
                        4,
                        128,
                        KV_BYTES,
                    )
                    compare_reference(table, ref)
                yield {
                    "layer": layer,
                    "head": head,
                    "step": step,
                    "page": p,
                    "budget": budget,
                    "table": table,
                }


def compare_reference(table, ref):
    for method, metrics in table.items():
        for key, value in metrics.items():
            if ref[method][key] is not None:
                np.testing.assert_allclose(
                    value, ref[method][key], atol=2e-5, rtol=2e-5
                )


def digest(path):
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quest_summary(samples):
    result = []
    for p in PAGES:
        for b in BUDGETS:
            rows = [s["table"] for s in samples if s["page"] == p and s["budget"] == b]
            mean = {
                name: {
                    metric: float(np.mean([row[name][metric] for row in rows]))
                    for metric in fields
                }
                for name, fields in rows[0].items()
            }
            a, q = mean["quest"], mean["qsa"]
            go = (
                a["attention_mass_recall"] >= q["attention_mass_recall"]
                and a["output_l2_error"] <= q["output_l2_error"]
                and a["output_cosine_error"] <= q["output_cosine_error"]
                and a["metadata_bytes"] + a["kv_bytes"]
                <= q["metadata_bytes"] + q["kv_bytes"]
            )
            result.append(
                {
                    "page": p,
                    "budget": b,
                    "samples": len(rows),
                    "mean": mean,
                    "verdict": "GO" if go else "DROP",
                }
            )
    return result


def lease_summary(pairs):
    return {lag: summary([x for x in pairs if x["lag"] == lag]) for lag in (1, 2, 4)}


def replay_depth(root):
    import re

    depth = int(root.name)
    log = (root / "log").read_text()
    steps = [
        list(map(int, row))
        for row in re.findall(r"decode (\d+) n_past (\d+) token (\d+)", log)
    ]
    if [(s, past) for s, past, _ in steps] != [(i, depth + i) for i in range(16)]:
        raise ValueError("incomplete decode")
    hbm = (root / "hbm").read_text()
    peak = max(
        float(x) for x in re.findall(r"Sensor (?:memory|HBM \d).*?: ([\d.]+)", hbm)
    )
    if peak > 62:
        raise ValueError("preflight temperature too high")
    aligned = {}
    for layer in LAYERS:
        _, rows = index_trace(root, layer)
        aligned[layer] = [
            {"step": i, "match": row[3], "max_abs_error": row[4]}
            for i, row in enumerate(rows)
        ]
    print(depth, "alignment passed", flush=True)
    by_layer = {}
    all_pairs = []
    samples = []
    for layer in LAYERS:
        keys, rows = index_trace(root, layer)
        pairs = lease_layer(keys, rows, depth)
        all_pairs.extend(pairs)
        by_layer[layer] = {"lease": lease_summary(pairs), "pairs": pairs}
        if layer in ATTN:
            subset = list(attention_layer(root, layer))
            by_layer[layer]["quest"] = quest_summary(subset)
            samples.extend(subset)
        print(depth, layer, "done", flush=True)
    files = {
        f.name: {"bytes": f.stat().st_size, "sha256": digest(f)}
        for f in sorted(root.glob("*.bin"))
    }
    quest = quest_summary(samples)
    return {
        "preflight_hbm_c": peak,
        "preflight": hbm,
        "decode_step_past_token": steps,
        "alignment": aligned,
        "minimum_match": min(x["match"] for a in aligned.values() for x in a),
        "lease": lease_summary(all_pairs),
        "layers": by_layer,
        "quest": quest,
        "quest_verdict": "GO"
        if any(r["verdict"] == "GO" and r["budget"] == 2048 for r in quest)
        else "DROP",
        "attention_samples": samples,
        "raw_files": files,
    }


RECEIPT = Path("QSA-LEASE-AND-QUEST-OFFLINE-SCREEN-1-MI210.json")


def finalize():
    depths = {
        str(d): json.loads((Path(str(d)) / "result.json").read_text()) for d in DEPTHS
    }
    leases = [d["lease"]["1"]["fraction"] for d in depths.values()]
    go = any(
        all(
            any(
                row["budget"] == 2048 and row["page"] == p and row["verdict"] == "GO"
                for row in d["quest"]
            )
            for d in depths.values()
        )
        for p in PAGES
    )
    result = {
        "schema": "epyc.qsa_lease_quest_offline_screen.mi210.v2",
        "status": "COMPLETE",
        "depths": depths,
        "lease_verdict": "GO" if np.mean(leases) >= 0.30 else "DROP",
        "quest_verdict": "GO" if go else "DROP",
        "model": "ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M",
        "device": "MI210 HIP:0",
        "revision": "3be46ad2aeaff3f2907535607935b1ed50b7249c",
        "canonical": "EIR 91a30e125 (last script change 9a36b7ad3)",
        "prompt": "WikiText-2 test raw followed by sorted scratch src/**/*.cpp, exact token prefixes",
        "hashes": {
            f: digest(Path(f))
            for f in [
                "prompt.txt",
                "capture.cpp",
                "run.sh",
                "qsa_lease_quest_tap.patch",
                "tests/mi210_sample.npz",
                Path(__file__).name,
            ]
        },
        "settings": {
            "batch": 1024,
            "greedy": True,
            "steps": 16,
            "index_q": [4, 128],
            "w": WEIGHTS.tolist(),
            "ratio": 4,
            "index_top_k": 2048,
            "cell_width": 2051,
            "attention_q": [16, 256],
            "kv_heads": 2,
            "k": "q8_0",
            "v": "q4_0",
            "scale": 1 / 16,
            "sink": 4,
            "window": 128,
            "heads": [0, 8],
            "steps_screened": [0, 7, 15],
        },
        "methods": [
            "Indexer uses SUM_ROWS(ReLU(dot)) with implicit unit weights. Mean pooling, RMSNorm, RoPE. Incomplete block gets +1e9. Padded cells masked.",
            "Alignment uses actual overlap of 2051 live cells with stable recomputed top-k, minimum 0.99 per step. Also checks full block scores and masked cutoff.",
            "Lease uses 512 top complete blocks at anchor, frozen through each lag. Margin = envelope - threshold. Jaccard uses live cell IDs. DROP below 30% pooled lag-1 certification.",
            "Contiguous unshifted causal prefix through decode token. CPU FP32 dequantization. Full-K LSA oracle. Vectorized canonical screen checked against reference on live 32K and test fixtures.",
            "Matched retrieval caps per head at 416 bytes/token. Quest takes whole pages. Metadata is logical selector reads per query: FP32 min/max, shared QSA FP32 pooled keys charged once, LSA full Q8 keys. Dense has no selector. No amortization or measured hardware traffic.",
            "Analyst Quest rule: at 2048 one fixed page size must match or beat QSA mean mass, L2, cosine and total bytes at every depth. Other budgets are sensitivity only.",
            "Single prompt trajectory per depth. Raw files hashed before removal. 32K includes extra view aliases excluded from replay.",
        ],
    }
    result["raw_bytes"] = sum(
        f["bytes"] for d in depths.values() for f in d["raw_files"].values()
    )
    result["lease_pooled"] = lease_summary(
        [
            pair
            for d in depths.values()
            for layer in d["layers"].values()
            for pair in layer["pairs"]
        ]
    )
    result["quest_pooled"] = quest_summary(
        [s for d in depths.values() for s in d["attention_samples"]]
    )
    RECEIPT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def cleanup():
    """Only remove files whose size and digest still match the completed receipt."""
    receipt = json.loads(RECEIPT.read_text())
    if receipt["status"] != "COMPLETE" or set(receipt["depths"]) != set(
        map(str, DEPTHS)
    ):
        raise ValueError("incomplete receipt")
    verified = []
    for depth, data in receipt["depths"].items():
        for name, info in data["raw_files"].items():
            f = Path(depth) / name
            if (
                Path(name).name != name
                or f.suffix != ".bin"
                or f.is_symlink()
                or f.stat().st_size != info["bytes"]
                or digest(f) != info["sha256"]
            ):
                raise ValueError(f"not verified: {f}")
            verified.append(f)
    for f in verified:
        f.unlink()
    print("Verified and removed", len(verified), "capture files")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["--live"]:
        directory = Path(sys.argv[2])
        (directory / "result.json").write_text(
            json.dumps(replay_depth(directory), allow_nan=False)
        )
    elif sys.argv[1:] == ["--cleanup"]:
        cleanup()
    elif sys.argv[1:] == ["--finalize"]:
        finalize()
    else:
        main()
