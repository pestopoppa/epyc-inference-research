#!/usr/bin/env python3
"""Offline draft-head candidate recall; byte counts describe packed inference traffic."""
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader

CAP = Path("/mnt/raid0/llm/tmp/qwen4_flashhead_screen_20261208")
MODEL = Path("/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf")
OUT = Path("data/dec10-non-inference/INF50-PLASM-2BIT-HEAD-SCREEN-1.json")


def quantize_groups(w):
    """plasm: four LS iterations, fp16 stored scale, then final codes."""
    x = w.reshape(-1, 128)
    s = np.float32(0.9957) * np.sqrt(np.mean(x * x, axis=1))
    for _ in range(4):
        inv = np.divide(1, s, out=np.zeros_like(s), where=s > 0)
        level = np.clip(np.rint(x * inv[:, None] + 1.5), 0, 3) - 1.5
        num = np.sum(x * level, axis=1)
        den = np.sum(level * level, axis=1)
        s = np.divide(num, den, out=s.copy(), where=(num > 0) & (den > 0))
    s = s.astype(np.float16).astype(np.float32)
    inv = np.divide(1, s, out=np.zeros_like(s), where=s > 0)
    code = np.clip(np.rint(x * inv[:, None] + 1.5), 0, 3)
    return ((code - 1.5) * s[:, None]).reshape(w.shape)


def top_indices(scores, k):
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1, kind="stable"), axis=1)


def chunk_candidates(scores, k=256, chunk=128):
    n, v = scores.shape
    pad = (-v) % chunk
    x = np.pad(scores, ((0, 0), (0, pad)), constant_values=-np.inf).reshape(n, -1, chunk)
    local = x.argmax(axis=2)
    ids = local + np.arange(x.shape[1])[None, :] * chunk
    vals = np.take_along_axis(x, local[:, :, None], axis=2)[:, :, 0]
    # plasm picker: each of 64 lanes selects its own top four chunk winners.
    selected = []
    for lane in range(64):
        ix = np.arange(lane, x.shape[1], 64)
        if len(ix):
            selected.append(np.take_along_axis(ids[:, ix], top_indices(vals[:, ix], min(4, len(ix))), axis=1))
    return np.concatenate(selected, axis=1)[:, :k]


def recall(truth, candidates):
    hit = (truth[:, :, None] == candidates[:, None, :]).any(axis=2)
    return {f"top{k}": float(hit[:, :k].mean()) for k in (1, 8, 16)}


def baseline_recall(q, h, truth):
    """Reconstruct prior SVD and saved raw-mean FlashHead to recover top-8."""
    v = len(q)
    w = np.empty((v, 2048), np.float32)
    for i in range(0, v, 8192):
        b = q[i:i + 8192]
        scale = b[:, :, :2].copy().view(np.float16).astype(np.float32)
        w[i:i + len(b)] = (b[:, :, 2:].view(np.int8).astype(np.float32) * scale).reshape(-1, 2048)
    _, u = np.linalg.eigh((w.T @ w).astype(np.float64))
    vr = u[:, ::-1][:, :128].astype(np.float32)
    a = w @ vr
    scale = np.abs(a).max(1, keepdims=True) / 127 + 1e-20
    a = np.rint(a / scale).astype(np.float32) * scale
    x = h @ vr
    hits = []
    for i in range(0, len(h), 64):
        cand = top_indices(x[i:i + 64] @ a.T, 8192)
        hits.append((truth[i:i + 64, :, None] == cand[:, None, :]).any(axis=2))
    hit = np.concatenate(hits)
    svd = {f"top{k}": float(hit[:, :k].mean()) for k in (1, 8, 16)}
    assign = np.load(CAP / "assign_c7760.npy")
    order = np.argsort(assign, kind="stable")
    c = w[order].reshape(7760, 32, 2048).mean(1)
    scale = np.abs(c).max(1, keepdims=True) / 127 + 1e-20
    c = np.rint(c / scale).astype(np.float32) * scale
    clusters = top_indices(h @ c.T, 512)
    hit = (assign[truth][:, :, None] == clusters[:, None, :]).any(axis=2)
    flash = {f"top{k}": float(hit[:, :k].mean()) for k in (1, 8, 16)}
    return {"svd_r128_top8192": svd, "flash_rawmean_c7760_b32_int8_p512": flash}


def main():
    meta = json.loads((CAP / "capture_meta.json").read_text())
    h = np.fromfile(CAP / "mtp_hc_head.f32", dtype=np.float32).reshape(-1, 2048)[meta[0]["first_row"]:]
    assert len(h) == sum(m["n_vectors"] for m in meta)
    t = next(t for t in GGUFReader(MODEL).tensors if t.name == "output.weight")
    assert t.tensor_type.name == "Q8_0"
    v = 248320
    q = np.asarray(t.data).view(np.uint8).reshape(v, 64, 34)
    exact = np.empty((len(h), v), dtype=np.float32)
    approx = np.empty_like(exact)
    for start in range(0, v, 4096):
        b = q[start:start + 4096]
        scale = b[:, :, :2].copy().view(np.float16).astype(np.float32)
        w = (b[:, :, 2:].view(np.int8).astype(np.float32) * scale).reshape(-1, 2048)
        exact[:, start:start + len(w)] = h @ w.T
        approx[:, start:start + len(w)] = h @ quantize_groups(w).T
        print(start, flush=True)
    truth = top_indices(exact, 16)
    chunk = chunk_candidates(approx)
    glob = top_indices(approx, 256)
    receipt = json.loads((CAP / "QWEN4-FLASHHEAD-OFFLINE-SCREEN-1.json").read_text())
    screen_bytes = v * (2048 // 4 + 16 * 2)
    row_bytes = 2176
    methods = {}
    for name, cand in (("chunk_lane_top4", chunk), ("global_top256", glob)):
        methods[name] = {"recall": recall(truth, cand), "bytes_per_token": screen_bytes + 256 * row_bytes,
                         "screen_bytes": screen_bytes, "exact_rescore_bytes": 256 * row_bytes,
                         "resident_bytes_including_q8_head": screen_bytes + v * row_bytes}
    methods["exact_q8"] = {"recall": {"top1": 1.0, "top8": 1.0, "top16": 1.0}, "bytes_per_token": v * row_bytes,
                           "resident_bytes_including_q8_head": v * row_bytes}
    del exact, approx
    baseline = baseline_recall(q, h, truth)
    for key in ("svd_r128_top8192", "flash_rawmean_c7760_b32_int8_p512"):
        old = receipt["results"][key]
        assert abs(baseline[key]["top1"] - old["aggregate"]["top1_containment"]) < 1e-9
        assert abs(baseline[key]["top16"] - old["aggregate"]["top16_containment"]) < 1e-9
        methods[key] = {"recall": baseline[key],
                        "bytes_per_token": old["bytes_per_pos"], "source": "reconstructed; top1 and top16 cross-checked against existing receipt",
                        "resident_bytes_including_q8_head": old["centroid_bytes"] + v * row_bytes}
    result = {"id": "INF50-PLASM-2BIT-HEAD-SCREEN-1", "n_vectors": len(h), "n_prompts": len(meta),
              "model": str(MODEL), "model_sha256_from_prior_receipt": receipt["mtp_sha256"],
              "recall_definition": "mean fraction of oracle top-k contained in exact-rescored candidates",
              "byte_convention": "modeled packed weight reads per token, excludes projection matrix, activations, indices and intermediate buffers; MB is decimal",
              "footprint_convention": "Q8 head plus packed screen weights; excludes projection matrix, cluster mapping, activations, temporary buffers and allocator overhead",
              "screen_storage_bytes": screen_bytes, "methods": methods,
              "boundary": "Draft head only; never approximate target LM head; reject lossy Q8_0 to Q4_0 repack.",
              "verdict": "DROP", "verdict_basis": "Screen traffic alone exceeds 60 MB and exceeds SVD and FlashHead traffic; offline recall does not establish speed or acceptance."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
