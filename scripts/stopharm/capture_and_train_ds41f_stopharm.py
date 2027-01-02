#!/usr/bin/env python3
"""DS41F-1214 StopHarm capture + numpy MLP trainer + Clopper-Pearson certifier.

Zero GPU, numpy only.  Live capture is opt-in via ``--capture-url``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import struct
import urllib.request
from pathlib import Path

import numpy as np

SCHEMA = "epyc.colab_stopharm_predictor_qwen.v1"
MODEL_ID = "DeepSeek-V4.1-Flash-1214-AD-MXFP4"
HIDDEN_SIZE = 5120
HC = 4
FEAT_DIM = HIDDEN_SIZE * HC
N_SCALARS = 6
INPUT_DIM = FEAT_DIM + N_SCALARS
LAYER_INDEX = 26
CLOSE_SUFFIX = "\n</think>\n"
SCALARS = [
    "pos",
    "log1p_pos",
    "dist_prev_ckpt",
    "mean_top20_entropy_last8",
    "norm_delta_hidden",
    "cos_hidden_delta",
]
ALPHAS = (0.01, 0.02, 0.05)
WEIGHTS_FILE = "stopharm_predictor.safetensors"
MANIFEST_FILE = "stopharm_threshold_manifest.json"


# ---------------------------------------------------------------- capture
def decode_hidden_f16_b64(b64_str: str, expected_dim: int) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    if len(raw) != expected_dim * 2:
        raise ValueError(f"expected {expected_dim * 2} bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def build_capture_request(prompt: str, tap_layer: int = LAYER_INDEX, max_tokens: int = 2048) -> dict:
    return {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "stopharm_dump_hidden": True,
        "stopharm_tap_layer": tap_layer,
        "stopharm_checkpoints": True,
    }


def build_truncation_eval_request(
    prefix_text: str, close_suffix: str = CLOSE_SUFFIX, max_tokens: int = 128
) -> dict:
    return {
        "prompt": prefix_text + close_suffix,
        "n_predict": max_tokens,
        "temperature": 0.0,
    }


def label_trajectory_checkpoints(full_correct: bool, ckpt_truncated_correct: list[bool]) -> list[int]:
    return [int(bool(full_correct) and not bool(t)) for t in ckpt_truncated_correct]


# ---------------------------------------------------------------- MLP (exact GELU matching C++ common_stopharm_gelu)
_INV_SQRT2 = 0.7071067811865475244
_INV_SQRT2PI = 0.39894228040143267794
_VERF = np.vectorize(math.erf, otypes=[np.float64])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _gelu(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (0.5 * x64 * (1.0 + _VERF(x64 * _INV_SQRT2))).astype(np.float32)


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    cdf = 0.5 * (1.0 + _VERF(x64 * _INV_SQRT2))
    pdf = np.exp(-0.5 * x64 * x64) * _INV_SQRT2PI
    return (cdf + x64 * pdf).astype(np.float32)


def train_stopharm_mlp_numpy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    widths: tuple[int, int] = (128, 32),
    epochs: int = 25,
    lr: float = 1e-3,
    seed: int = 42,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float32).reshape(-1)
    n, d = X.shape
    mean = X.mean(0)
    std = np.maximum(X.std(0), 1e-6)
    Xn = (X - mean) / std
    dims = [d, widths[0], widths[1], 1]
    p: dict[str, np.ndarray] = {}
    for i, k in enumerate(("net.0", "net.2", "net.4")):
        p[f"{k}.weight"] = (
            rng.standard_normal((dims[i + 1], dims[i])) * math.sqrt(2.0 / dims[i])
        ).astype(np.float32)
        p[f"{k}.bias"] = np.zeros(dims[i + 1], dtype=np.float32)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb, yb = Xn[idx], y[idx]
            a1 = xb @ p["net.0.weight"].T + p["net.0.bias"]
            h1 = _gelu(a1)
            a2 = h1 @ p["net.2.weight"].T + p["net.2.bias"]
            h2 = _gelu(a2)
            z = h2 @ p["net.4.weight"].T + p["net.4.bias"]
            dz = (_sigmoid(z) - yb[:, None]) / len(idx)
            g: dict[str, np.ndarray] = {}
            g["net.4.weight"] = dz.T @ h2
            g["net.4.bias"] = dz.sum(0)
            d2 = (dz @ p["net.4.weight"]) * _gelu_grad(a2)
            g["net.2.weight"] = d2.T @ h1
            g["net.2.bias"] = d2.sum(0)
            d1 = (d2 @ p["net.2.weight"]) * _gelu_grad(a1)
            g["net.0.weight"] = d1.T @ xb
            g["net.0.bias"] = d1.sum(0)
            step += 1
            for k, gr in g.items():
                m[k] = b1 * m[k] + (1 - b1) * gr
                v2[k] = b2 * v2[k] + (1 - b2) * gr * gr
                mh = m[k] / (1 - b1**step)
                vh = v2[k] / (1 - b2**step)
                p[k] = (p[k] - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
    out = {"feat_mean": mean.astype(np.float32), "feat_std": std.astype(np.float32)}
    out.update(p)
    return out


def predict_stopharm_mlp(weights: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    x = (np.asarray(X, dtype=np.float32) - weights["feat_mean"]) / weights["feat_std"]
    h = _gelu(x @ weights["net.0.weight"].T + weights["net.0.bias"])
    h = _gelu(h @ weights["net.2.weight"].T + weights["net.2.bias"])
    z = h @ weights["net.4.weight"].T + weights["net.4.bias"]
    return _sigmoid(z.astype(np.float64)).reshape(-1)


# ---------------------------------------------------------------- certifier
def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Bin(n, p), log-space exact summation."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    lg = math.lgamma(n + 1)
    terms = [
        lg - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        for i in range(k + 1)
    ]
    mx = max(terms)
    return min(1.0, math.exp(mx) * sum(math.exp(t - mx) for t in terms))


def clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    """One-sided exact upper bound: smallest p with P(X<=k | p) <= delta."""
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def certify_thresholds(
    traj_scores: list[np.ndarray],
    traj_harm: list[np.ndarray],
    alphas: tuple[float, ...] = ALPHAS,
    delta: float = 0.05,
    max_candidates: int = 2000,
) -> dict:
    scores = [np.asarray(s, dtype=np.float64) for s in traj_scores]
    harm = [np.asarray(h) for h in traj_harm]
    n = len(scores)
    allv = np.unique(np.concatenate(scores)) if n else np.array([])
    if len(allv) > max_candidates:
        allv = allv[np.linspace(0, len(allv) - 1, max_candidates).astype(int)]
    env = 0.0
    curve: list[tuple[float, float]] = []
    for tau in allv:
        k = 0
        for s, h in zip(scores, harm, strict=True):
            hit = np.flatnonzero(s <= tau)
            if hit.size and h[hit[0]]:
                k += 1
        env = max(env, clopper_pearson_upper(k, n, delta))
        curve.append((float(tau), env))
    out: dict = {}
    for a in alphas:
        ok = [(t, u) for t, u in curve if u <= a]
        key = f"{a:g}" if f"{a:g}" in ("0.01", "0.02", "0.05") else str(a)
        if ok:
            t, u = ok[-1]
            out[key] = {"certified": True, "tau": t, "calib_ucb": u, "delta": delta}
        else:
            out[key] = {"certified": False, "tau": None, "calib_ucb": None, "delta": delta}
    return out


# ---------------------------------------------------------------- safetensors
def write_safetensors(path, tensors: dict[str, np.ndarray]) -> None:
    header: dict = {}
    blobs = []
    off = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        b = arr.tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def read_safetensors(path) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    (hl,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + hl])
    base = 8 + hl
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data[base + a : base + b], dtype="<f4").reshape(info["shape"]).copy()
    return out


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_stopharm_artifact(
    out_dir,
    weights: dict[str, np.ndarray],
    thresholds: dict,
    layer_index: int = LAYER_INDEX,
    hidden_size: int = HIDDEN_SIZE,
    model_id: str = MODEL_ID,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wpath = out / WEIGHTS_FILE
    write_safetensors(wpath, weights)
    input_dim = int(weights["feat_mean"].shape[0])
    feat_dim = input_dim - N_SCALARS
    widths = [int(weights["net.0.weight"].shape[0]), int(weights["net.2.weight"].shape[0])]
    params = int(sum(weights[k].size for k in weights if k.startswith("net.")))
    manifest = {
        "schema": SCHEMA,
        "model_id": model_id,
        "architecture": "deepseek41",
        "weights_file": WEIGHTS_FILE,
        "weights_sha256": _sha256(wpath),
        "layer_index": layer_index,
        "hidden_size": hidden_size,
        "feat_dim": feat_dim,
        "input_dim": input_dim,
        "close_suffix": CLOSE_SUFFIX,
        "feature_spec": {
            "checkpoint": "paragraph boundary (\\n\\n) inside thinking",
            "hidden": "last-token intermediate-layer hidden at checkpoint",
            "normalize": "feat_mean/feat_std in weights file",
            "scalars": SCALARS,
        },
        "probe": {"output": "sigmoid P(stop_harm)", "params": params, "widths": widths},
        "tensor_schema": {
            k: {"dtype": "float32", "shape": list(v.shape)} for k, v in sorted(weights.items())
        },
        "certifier": "P11 exact-binomial Clopper-Pearson, cumulative envelope over ascending tau",
        "stop_rule": "stop at first checkpoint t with score(h_<=t) <= tau",
        "thresholds": thresholds,
    }
    mpath = out / MANIFEST_FILE
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "SHA256SUMS").write_text(
        f"{_sha256(wpath)}  {WEIGHTS_FILE}\n{_sha256(mpath)}  {MANIFEST_FILE}\n"
    )
    return manifest


# ---------------------------------------------------------------- CLI
def _synthetic(dim: int, n_traj: int, n_ckpt: int, seed: int):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for _ in range(n_traj):
        X = rng.standard_normal((n_ckpt, dim + N_SCALARS)).astype(np.float32)
        y = (rng.random(n_ckpt) < 0.3).astype(np.int64)
        X[:, 0] += 3.0 * y
        Xs.append(X)
        ys.append(y)
    return Xs, ys


def _smoke(out_dir: str, dim: int = 32) -> dict:
    Xs, ys = _synthetic(dim, 400, 4, 0)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    w = train_stopharm_mlp_numpy(X, y, epochs=5)
    scores = [predict_stopharm_mlp(w, x) for x in Xs]
    thr = certify_thresholds(scores, ys)
    return export_stopharm_artifact(
        out_dir, w, thr, hidden_size=dim // HC if dim % HC == 0 else dim
    )


# ---------------------------------------------------------------- HTTP driver
def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().strip(".").lower()).replace(",", "")


def extract_final_answer(text: str) -> str:
    """\\boxed{...} (last, brace-balanced) > last number > normalized tail line."""
    i = text.rfind("\\boxed{")
    if i >= 0:
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth == 0:
            return _norm(text[i + 7 : j - 1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if nums:
        return nums[-1]
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return _norm(lines[-1]) if lines else ""


def answer_matches(text: str, gold: str) -> bool:
    got, want = extract_final_answer(text), extract_final_answer(str(gold))
    if got == want:
        return True
    try:
        return math.isclose(float(got), float(want), rel_tol=0, abs_tol=1e-9)
    except ValueError:
        return _norm(str(gold)) == got


def _post(url: str, payload: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + "/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read())


def _ckpt_features(c: dict) -> np.ndarray:
    h = decode_hidden_f16_b64(c["hidden_f16_b64"], int(c["hidden_dim"]))
    return np.concatenate([h, np.array([float(c[k]) for k in SCALARS], dtype=np.float32)])


def capture_trajectory(url: str, rec: dict, tap_layer: int) -> dict | None:
    prompt = rec["prompt"]
    resp = _post(url, build_capture_request(prompt, tap_layer))
    content = resp.get("content", "")
    ckpts = resp.get("stopharm_checkpoints") or []
    think, sep, _ = content.partition("</think>")
    full_ok = answer_matches(content[len(think) + len(sep) :] if sep else content, rec["answer"])
    bounds = [m.start() for m in re.finditer("\n\n", think)]
    feats, trunc = [], []
    for c in ckpts:
        i = int(c["ckpt_idx"])
        if i >= len(bounds):
            continue
        ev = _post(url, build_truncation_eval_request(prompt + think[: bounds[i]], CLOSE_SUFFIX))
        trunc.append(answer_matches(ev.get("content", ""), rec["answer"]))
        feats.append(_ckpt_features(c))
    if not feats:
        return None
    return {
        "id": rec.get("id"),
        "X": np.stack(feats),
        "y": np.array(label_trajectory_checkpoints(full_ok, trunc), dtype=np.int64),
    }


def _load_jsonl(path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def capture_and_train(
    url: str, prompts_jsonl: str, out_dir: str, tap_layer: int = LAYER_INDEX, resume_cache: str | None = None
) -> dict:
    cache: dict[str, dict] = {}
    if resume_cache and Path(resume_cache).exists():
        for r in _load_jsonl(resume_cache):
            cache[str(r["id"])] = r
    trajs = []
    for rec in _load_jsonl(prompts_jsonl):
        key = str(rec["id"])
        if key not in cache:
            t = capture_trajectory(url, rec, tap_layer)
            if t is None:
                continue
            cache[key] = {"id": key, "X": t["X"].tolist(), "y": t["y"].tolist()}
            if resume_cache:
                with open(resume_cache, "a") as f:
                    f.write(json.dumps(cache[key]) + "\n")
        r = cache[key]
        trajs.append((np.asarray(r["X"], dtype=np.float32), np.asarray(r["y"], dtype=np.int64)))
    if len(trajs) < 5:
        raise RuntimeError(f"need >=5 trajectories, got {len(trajs)}")
    order = np.random.default_rng(42).permutation(len(trajs))
    trajs = [trajs[i] for i in order]
    n = len(trajs)
    a, b = max(1, int(n * 0.6)), max(2, int(n * 0.8))
    b = min(b, n - 1)
    train, calib = trajs[:a], trajs[a:b]
    w = train_stopharm_mlp_numpy(
        np.concatenate([x for x, _ in train]), np.concatenate([y for _, y in train]), epochs=25
    )
    thr = certify_thresholds(
        [predict_stopharm_mlp(w, x) for x, _ in calib], [y for _, y in calib], alphas=ALPHAS, delta=0.05
    )
    test = trajs[b:]
    tp = np.concatenate([predict_stopharm_mlp(w, x) for x, _ in test])
    ty = np.concatenate([y for _, y in test])
    thr["_test"] = {"n_traj": len(test), "n_ckpt": int(ty.size), "harm_rate": float(ty.mean())}
    hidden = int(trajs[0][0].shape[1]) - N_SCALARS
    del tp
    return export_stopharm_artifact(out_dir, w, thr, layer_index=tap_layer, hidden_size=hidden)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--capture-and-train", action="store_true")
    ap.add_argument("--capture-url", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prompts-jsonl", default=None)
    ap.add_argument("--tap-layer", type=int, default=LAYER_INDEX)
    ap.add_argument("--resume-cache", default=None)
    args = ap.parse_args(argv)
    if args.synthetic_smoke:
        if not args.out_dir:
            ap.error("--out-dir required")
        m = _smoke(args.out_dir)
        print(json.dumps({"ok": True, "weights_sha256": m["weights_sha256"]}))
        return 0
    if args.capture_and_train:
        if not args.capture_url:
            ap.error("--capture-url required for live capture")
        if not (args.prompts_jsonl and args.out_dir):
            ap.error("--prompts-jsonl and --out-dir required")
        m = capture_and_train(
            args.capture_url, args.prompts_jsonl, args.out_dir, args.tap_layer, args.resume_cache
        )
        print(json.dumps({"ok": True, "weights_sha256": m["weights_sha256"]}))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
