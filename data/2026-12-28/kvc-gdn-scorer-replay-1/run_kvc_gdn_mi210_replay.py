#!/usr/bin/env python3
"""KVC-GDN-SCORER-REPLAY-1 MI210 replay driver (GateSight MLP keep-list -> llama-server slot compaction).

  --stage-a --dumps-dir D --out J     overlap/Spearman of GateSight vs deployed Expected Attention (+random, key-norm
                                      controls) on D/prefix_{8k_niah,16k_lookup,32k_mixed}; futility verdict (top-20% > 0.8).
  --stage-b --dumps-dir D --server U --out J
                                      60-item pool; per item prefill once (slot save/restore) and run arms
                                      full / gatesight_flat / gatesight_gate / ea_deployed / knorm / random at keep {0.8,0.5}:
                                      teacher-forced top-K KL(full||arm) over the full greedy answer tokens and greedy
                                      completion scored lenient/strict (niah_scorer); verdict within_three_of_full.
                                      D/<item id>/ holds llama-gdn-dump output (gdn_feats.bin f16|f32, gdn_meta.json,
                                      ea_per_layer.bin, knorm_per_layer.bin, meta.json).
  --dry-run                           no GPU/HTTP: scorers, pool SHA-256, synthetic Stage A + Stage B (fake server).
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, "/mnt/raid0/llm/epyc-inference-research/scripts/benchmark")

import numpy as np

try:
    from niah_scorer import score_lenient, score_strict
except ImportError:  # pragma: no cover
    score_lenient = score_strict = None

GS_DIR = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/GateSight/configs/qwen38_27b")
POOL = Path("/mnt/raid0/llm/tmp/s1_ea_pool_screen/ea_pool_60items.json")
POOL_SHA_PREFIX = "b339748f"
N_FULL, N_KV, N_GDN, N_HEADS = 16, 4, 48, 48
# qwen35 GGUF tiles the 48 GDN value heads as [v_heads_per_group=3, n_group=16] vs HF [16, 3];
# un-permuting restores per-head correlation with mlp_scorers_umax.npz from ~0.15 to >0.99 across all 48 GDN layers.
GGUF_TO_HF_HEAD_PERM = np.arange(N_HEADS).reshape(3, 16).T.ravel()
N_SINK, N_RECENT, N_FUTURE = 8, 8, 128
KEEPS = (0.8, 0.5)
ARMS = ("gatesight_flat", "gatesight_gate", "ea_deployed", "knorm", "random")
STAGE_A_DUMPS = ("prefix_8k_niah", "prefix_16k_lookup", "prefix_32k_mixed")
FUTILITY_THRESHOLD = 0.8
N_PREDICT = 48
N_PROBS = 20
SEED = 20261228
MODEL_NAME = "Qwen3.8-27B-Q8_0"
KEYSET_SIZE = 385


def _erf(x):
    # Abramowitz-Stegun 7.1.26 is too coarse; use a vectorised erf via numpy's math fallback
    return np.vectorize(math.erf)(x)


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


# ---- verbatim from GateSight kvc_plugin/scorer.py (numpy only) -------------------------------------------------
def kv_gate_scores(path, stat="mean"):
    with open(path) as source:
        g = np.asarray(json.load(source)["scores"][stat], dtype=np.float64)
    assert g.shape == (16, 24), f"unexpected gate score shape {g.shape}"
    return g.reshape(16, 4, 6).mean(-1)


def _proportional_budget(target, weights, upper, lower):
    """Integer budgets proportional to ``weights``, each within [lower, upper]
    and summing to ``target``.

    The real-valued solution is k_i = clip(lam * w_i, lower, upper) for the lam
    at which the clipped values sum to ``target`` (water-filling with box
    constraints); it is found exactly on the piecewise-linear breakpoints.
    Entries at a bound stay there; the others are rounded to integers by
    largest remainder, ties broken by index so the result is deterministic.
    """
    w = np.asarray(weights, dtype=np.float64)
    h = len(w)
    assert h > 0 and np.all(w > 0) and np.all(np.isfinite(w)), (
        f"budget weights must be positive and finite: {w}"
    )
    assert lower * h <= target <= upper * h, (
        f"budget {target} not reachable with {h} entries in [{lower}, {upper}]"
    )
    if target == lower * h:
        return np.full(h, lower, dtype=np.int64)
    if target == upper * h:
        return np.full(h, upper, dtype=np.int64)

    def clipped_total(lam):
        return float(np.minimum(upper, np.maximum(lower, lam * w)).sum())

    points = np.unique(np.concatenate([lower / w, upper / w]))
    totals = np.array([clipped_total(point) for point in points])
    j = int(np.searchsorted(totals, target))
    assert 0 < j < len(points), (target, totals)
    low, high = points[j - 1], points[j]
    mid = (low + high) / 2
    active = (lower < mid * w) & (mid * w < upper)
    assert active.any(), (target, low, high)
    fixed = clipped_total(low) - float((low * w[active]).sum())
    lam = (target - fixed) / float(w[active].sum())

    real = lam * w
    k = np.empty(h, dtype=np.int64)
    at_lower = real <= lower
    at_upper = real >= upper
    k[at_lower] = lower
    k[at_upper] = upper
    free = ~(at_lower | at_upper)
    base = np.floor(real[free]).astype(np.int64)
    short = target - int(k[~free].sum()) - int(base.sum())
    assert 0 <= short <= len(base), (short, len(base))
    fraction = real[free] - base
    base[np.argsort(-fraction, kind="stable")[:short]] += 1
    k[free] = base
    assert k.sum() == target, f"allocation drifted: {k.sum()} != {target}"
    assert np.all((lower <= k) & (k <= upper)), (k, lower, upper)
    return k


def layer_power_budget(gate_kv, n, p, gamma, k_min=4):
    """Per-layer budgets proportional to the gate weight ** gamma.

    Returns a (16, 4) array whose rows are constant: the four KV heads of a
    layer share the layer's budget, and the allocation itself is made over the
    16 layers so that no rounding can split the heads of one layer.
    """
    g = np.asarray(gate_kv, dtype=np.float64)
    w = np.clip(g.mean(1), 1e-12, None) ** float(gamma)
    k_avg = round(p * n)
    per_layer = _proportional_budget(k_avg * 16, w, n, min(k_min, k_avg))
    return np.repeat(per_layer[:, None], 4, axis=1)




# ---- GateSight MLP ----------------------------------------------------------------------------------------------
def load_scorers(path):
    z = np.load(path, allow_pickle=False)
    keys = list(z.keys())
    if len(keys) != KEYSET_SIZE:
        raise SystemExit(f"npz: expected {KEYSET_SIZE} keys, got {len(keys)}")
    meta = json.loads(str(z["meta_json"]))
    params = {}
    for fi in range(N_FULL):
        d_in = 432 if fi == 0 else 864
        for h in range(N_KV):
            p = f"free3__full__L{fi}__kv{h}__"
            q = {k: z[p + k].astype(np.float64) for k in ("mu", "sd", "W1", "b1", "W2", "b2")}
            shapes = {"mu": (d_in,), "sd": (d_in,), "W1": (64, d_in), "b1": (64,), "W2": (1, 64), "b2": (1,)}
            for k, s in shapes.items():
                if q[k].shape != s or not np.isfinite(q[k]).all():
                    raise SystemExit(f"npz: bad {p}{k} {q[k].shape} (want {s})")
            params[(fi, h)] = q
    return meta, params


def clamp_feats(f):
    return np.stack([np.clip(f[..., 0], 0.0, 1.0), np.minimum(f[..., 1], 0.0), np.maximum(f[..., 2], 0.0)], axis=-1)


def build_x(feats, linear_layers, full_layers, fi, window):
    prev = [j for j, layer in enumerate(linear_layers) if layer < full_layers[fi]][-window:]
    sel = clamp_feats(feats[prev].astype(np.float64))
    return sel.transpose(1, 0, 2, 3).reshape(sel.shape[1], -1)


def mlp_forward(x, p):
    xn = (x - p["mu"][None]) / p["sd"][None]
    hid = gelu(xn @ p["W1"].T + p["b1"][None])
    logit = hid @ p["W2"][0] + p["b2"][0]
    return 0.5 * (1.0 + np.tanh(0.5 * logit))


def gatesight_scores(feats, meta, params):
    """feats [48, n, 48, 3] -> per-(layer, kv-head) scores [16, n, 4]."""
    n = feats.shape[1]
    out = np.zeros((N_FULL, n, N_KV))
    for fi in range(N_FULL):
        x = build_x(feats, meta["linear_layers"], meta["full_layers"], fi, meta["window"])
        for h in range(N_KV):
            out[fi, :, h] = mlp_forward(x, params[(fi, h)])
    return out


# ---- metrics ----------------------------------------------------------------------------------------------------
def rank(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    s = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def topk_set(a, frac):
    k = max(1, math.ceil(frac * len(a)))
    return set(np.argsort(-np.asarray(a), kind="stable")[:k].tolist()), k


def overlap(a, b, frac):
    sa, k = topk_set(a, frac)
    sb, _ = topk_set(b, frac)
    return len(sa & sb) / k


def pair_metrics(a, b):
    return {"spearman": spearman(a, b), "top10_overlap": overlap(a, b, 0.10), "top20_overlap": overlap(a, b, 0.20)}


# ---- keep list + HTTP payload -----------------------------------------------------------------------------------
def make_keep_positions(scores, keep, n_sink=N_SINK, n_recent=N_RECENT):
    """Strictly ascending keep list of round(keep*n) positions: sinks + recent tail + highest-scoring middle."""
    n = len(scores)
    n_keep = min(n, max(n_sink + n_recent, round(keep * n)))
    mid = np.arange(n_sink, max(n_sink, n - n_recent))
    order = mid[np.argsort(-scores[mid], kind="stable")]
    n_mid = max(0, n_keep - n_sink - n_recent)
    kept = set(range(min(n_sink, n))) | set(range(max(0, n - n_recent), n)) | set(order[:n_mid].tolist())
    return sorted(int(p) for p in kept)


def compact_payload(keep_positions, n, keep, scores=None):
    body = {"selector": "expected_attention", "keep_first": N_SINK, "keep_ratio": keep, "n_future": N_FUTURE,
            "keep_positions": [int(p) for p in keep_positions]}
    if scores is not None:
        body["external_scores"] = [float(s) for s in scores]
    return body


def validate_payload(body, n):
    """Mirror of tools/server handle_slots_compact validation; raises ValueError on a bad payload."""
    allowed = {"selector", "keep_first", "keep_ratio", "n_future", "keep_positions", "external_scores"}
    if set(body) - allowed:
        raise ValueError(f"unknown keys {set(body) - allowed}")
    if body["selector"] != "expected_attention":
        raise ValueError("selector")
    if not (isinstance(body["keep_ratio"], float) and 0.0 <= body["keep_ratio"] <= 1.0):
        raise ValueError("keep_ratio")
    kp = body["keep_positions"]
    if not kp or any(not isinstance(p, int) or isinstance(p, bool) for p in kp):
        raise ValueError("keep_positions must be non-empty ints")
    if kp[0] < 0 or kp[-1] >= n or any(b <= a for a, b in itertools.pairwise(kp)):
        raise ValueError("keep_positions must be strictly ascending within [0, n)")
    if not set(range(min(body["keep_first"], n))) <= set(kp):
        raise ValueError("sinks missing from keep_positions")
    if "external_scores" in body:
        es = body["external_scores"]
        if len(es) != n or not all(isinstance(s, float) and math.isfinite(s) for s in es):
            raise ValueError("external_scores must be n finite floats")
    json.dumps(body, allow_nan=False)


class Http:
    def __init__(self, base, timeout=900):
        self.base, self.timeout = base.rstrip("/"), timeout

    def post(self, path, body):
        req = urllib.request.Request(f"{self.base}/{path.lstrip('/')}", data=json.dumps(body, allow_nan=False).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())


# ---- dump loading -----------------------------------------------------------------------------------------------
def load_dump(d):
    """gdn-dump directory -> feats [n_gdn,n,H,3] f32 (from f16 or f32 file), ea [L,n], knorm [L,n,kvh], metas."""
    d = Path(d)
    gm = json.loads((d / "gdn_meta.json").read_text())
    em = json.loads((d / "meta.json").read_text())
    n, nh = gm["n_tok"], gm["n_heads"]
    dt = {"float32": np.float32, "float16": np.float16}.get(gm.get("dtype", "float32"))
    if dt is None:
        raise ValueError(f"unknown gdn_feats dtype {gm.get('dtype')}")
    feats = np.fromfile(d / "gdn_feats.bin", dtype=dt).reshape(gm["n_gdn_layers"], n, nh, 3).astype(np.float32)
    if nh == N_HEADS and not gm.get("hf_head_order", False):
        feats = feats[:, :, GGUF_TO_HF_HEAD_PERM, :]
    ea = np.fromfile(d / "ea_per_layer.bin", dtype=np.float32).reshape(em["n_attn_layers"], em["n_tok"])
    kn = np.fromfile(d / "knorm_per_layer.bin", dtype=np.float32).reshape(em["n_attn_layers"], em["n_tok"], em["n_kv_head"])
    if em["n_tok"] != n:
        raise ValueError("token count mismatch between GDN and EA dumps")
    return feats, ea, kn, gm, em


# ---- Stage A ----------------------------------------------------------------------------------------------------
def futility_verdict(mean_top20):
    return "FUTILITY_STOP_SCORER_NOT_THE_DIFFERENCE" if mean_top20 > FUTILITY_THRESHOLD else "PROCEED_TO_STAGE_B_KL_AND_60ITEM"


def analyse(gs_heads, ea, knorm, n_sink, n_recent, seed=SEED):
    """gs_heads [L,n,4], ea [L,n], knorm [L,n,H] -> per-layer + mean metrics for GateSight/random/key-norm vs EA."""
    n_layers, n_tok = ea.shape
    mid = slice(n_sink, n_tok - n_recent)
    gs, kn = gs_heads.mean(axis=2), knorm.mean(axis=2)
    rnd = np.random.default_rng(seed).random((n_layers, n_tok))
    pairs = {"gs_vs_ea": (gs, ea), "random_vs_ea": (rnd, ea), "knorm_vs_ea": (kn, ea),
             "random_vs_gs": (rnd, gs), "knorm_vs_gs": (kn, gs)}
    res = {"per_layer": {}, "mean_over_layers": {}}
    for name, (a, b) in pairs.items():
        rows = [pair_metrics(a[li, mid], b[li, mid]) for li in range(n_layers)]
        res["per_layer"][name] = rows
        res["mean_over_layers"][name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    top20 = res["mean_over_layers"]["gs_vs_ea"]["top20_overlap"]
    res["futility_rule"] = {"statistic": "mean_over_layers_gs_vs_ea_top20_overlap", "threshold": FUTILITY_THRESHOLD,
                            "value": top20, "verdict": futility_verdict(top20)}
    return res


def stage_a(dumps_dir, meta, params, names=STAGE_A_DUMPS):
    out = {}
    for name in names:
        feats, ea, kn, gm, em = load_dump(Path(dumps_dir) / name)
        if em["attn_layer_ids"] != meta["full_layers"] or gm["gdn_layer_ids"] != meta["linear_layers"]:
            raise SystemExit(f"{name}: layer ids differ from scorer meta")
        gs = gatesight_scores(feats, meta, params)
        out[name] = {"n_tok": int(ea.shape[1]), **analyse(gs, ea, kn, N_SINK, N_RECENT)}
    means = [out[k]["futility_rule"]["value"] for k in out]
    mean_top20 = float(np.mean(means))
    return {"task": "KVC-GDN-SCORER-REPLAY-1", "stage": "A", "prefixes": out,
            "futility_rule": {"statistic": "mean_over_prefixes_of_layer_mean_gs_vs_ea_top20_overlap",
                              "threshold": FUTILITY_THRESHOLD, "value": mean_top20, "verdict": futility_verdict(mean_top20)}}


# ---- Stage B ----------------------------------------------------------------------------------------------------
def pool_scores(gs, gate, mode):
    """gs [16,n,4] -> [n]. flat: uniform mean over layers+heads; gate: gate_heads-weighted mean over (layer, kv head)."""
    if mode == "flat":
        return gs.mean(axis=(0, 2))
    w = np.clip(np.asarray(gate, dtype=np.float64), 1e-12, None)
    return np.einsum("lnh,lh->n", gs, w) / w.sum()


def arm_scores(arm, gs, gate, knorm, n, seed):
    if arm == "gatesight_flat":
        return pool_scores(gs, gate, "flat")
    if arm == "gatesight_gate":
        return pool_scores(gs, gate, "gate")
    if arm == "knorm":
        return knorm.mean(axis=(0, 2))
    if arm == "random":
        return np.random.default_rng(seed).random(n)
    raise ValueError(arm)


def topk_kl(ref_logp, test_logp):
    """KL(ref || test) over the shared top-K support (both renormalised); dicts token -> logprob."""
    toks = sorted(set(ref_logp) & set(test_logp))
    if not toks:
        return float("nan")
    r = np.array([ref_logp[t] for t in toks]); t = np.array([test_logp[t] for t in toks])
    r = np.exp(r - r.max()); r /= r.sum()
    t = np.exp(t - t.max()); t /= t.sum()
    return float((r * (np.log(r + 1e-30) - np.log(t + 1e-30))).sum())


def steps_of(resp):
    """/completion (n_probs>0, post_sampling_probs=false) -> ([token ids], [{id: logprob}])."""
    cp = resp["completion_probabilities"]
    return [int(e["id"]) for e in cp], [{int(t["id"]): float(t["logprob"]) for t in e["top_logprobs"]} for e in cp]


def sampling(**kw):
    return dict(temperature=0.0, seed=42, cache_prompt=True, id_slot=0, **kw)


def score_pair(response, expected):
    return {"strict": bool(score_strict(response, expected)), "lenient": bool(score_lenient(response, expected))}


def teacher_forced_kl(http, prompt_ids, answer_ids, ref_steps):
    """Per answer step t: prompt+answer[:t], n_predict=1, n_probs=20 -> KL(ref_t || arm_t). Also flags non-clean cache reuse."""
    kls, extra = [], 0
    for t in range(len(answer_ids)):
        r = http.post("completion", {"prompt": prompt_ids + answer_ids[:t], "n_predict": 1, "n_probs": N_PROBS,
                                     "post_sampling_probs": False, **sampling()})
        kls.append(topk_kl(ref_steps[t], steps_of(r)[1][0]))
        extra += int(r.get("timings", {}).get("prompt_n", 0) > 2)
    return kls, extra


def restore(http, name, n):
    r = http.post("slots/0?action=restore", {"filename": name})
    if r.get("n_restored") != n:
        raise RuntimeError(f"restore {name}: {r}")


def prefill_once(http, item, ids):
    name = f"{item['id']}.bin"
    try:
        restore(http, name, len(ids))
        return name, False
    except (RuntimeError, urllib.error.URLError, urllib.error.HTTPError, KeyError):
        pass  # no usable snapshot yet: prefill below
    http.post("slots/0?action=erase", {})
    http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
    saved = http.post("slots/0?action=save", {"filename": name})
    if saved.get("n_saved") != len(ids):
        raise RuntimeError(f"save {name}: {saved}")
    return name, True


def run_item(http, item, dump, meta, params, gate, keeps=KEEPS, arms=ARMS):
    ids = http.post("tokenize", {"content": item["prefix"], "add_special": False, "parse_special": True})["tokens"]
    if len(ids) != item["n"]:
        raise RuntimeError(f"{item['id']}: tokenized {len(ids)} != pool n {item['n']}")
    suffix = http.post("tokenize", {"content": item["suffix"], "add_special": False, "parse_special": True})["tokens"]
    feats, _ea, kn, _gm, _em = dump
    n = len(ids)
    gs = gatesight_scores(feats, meta, params)
    name, _ = prefill_once(http, item, ids)

    http.post("slots/0?action=erase", {})
    restore(http, name, n)
    ref = http.post("completion", {"prompt": ids + suffix, "n_predict": N_PREDICT, "n_probs": N_PROBS,
                                   "post_sampling_probs": False, **sampling()})
    ans, ref_steps = steps_of(ref)
    rows = [{"id": item["id"], "kind": item["kind"], "arm": "full", "keep": 1.0, "response": ref["content"],
             **score_pair(ref["content"], item["expected"]), "kl_mean": 0.0, "n_answer_tokens": len(ans)}]
    for keep in keeps:
        for arm in arms:
            if arm == "ea_deployed":
                body = {"selector": "expected_attention", "keep_ratio": float(keep), "keep_first": N_SINK, "n_future": N_FUTURE}
            else:
                sc = arm_scores(arm, gs, gate, kn, n, SEED + int(item["id"].rsplit("-", 1)[-1]))
                body = compact_payload(make_keep_positions(sc, keep), n, float(keep))
                validate_payload(body, n)
            row = {"id": item["id"], "kind": item["kind"], "arm": arm, "keep": keep}
            for phase in ("greedy", "tf"):
                http.post("slots/0?action=erase", {})
                restore(http, name, n)
                cr = http.post("slots/0?action=compact", body)
                if phase == "greedy":
                    row["n_evicted"] = cr.get("n_evicted")
                    r = http.post("completion", {"prompt": ids + suffix, "n_predict": N_PREDICT, **sampling()})
                    row.update(response=r["content"], **score_pair(r["content"], item["expected"]))
                else:
                    kls, dirty = teacher_forced_kl(http, ids + suffix, ans, ref_steps)
                    row.update(kl_mean=float(np.nanmean(kls)) if kls else float("nan"), kl_steps=kls,
                               n_answer_tokens=len(ans), tf_dirty_steps=dirty)
            rows.append(row)
    return rows


def summarise(rows):
    """Per (arm, keep): n, strict/lenient hit counts, mean KL, within_three_of_full on the aggregate hit count."""
    full = [r for r in rows if r["arm"] == "full"]
    fs = {m: sum(r[m] for r in full) for m in ("strict", "lenient")}
    out = {"full": {"n": len(full), "strict": fs["strict"], "lenient": fs["lenient"]}}
    keys = sorted({(r["arm"], r["keep"]) for r in rows if r["arm"] != "full"}, key=lambda k: (-k[1], k[0]))
    for arm, keep in keys:
        sel = [r for r in rows if r["arm"] == arm and r["keep"] == keep]
        kl = [r["kl_mean"] for r in sel if math.isfinite(r["kl_mean"])]
        e = {"n": len(sel), "kl_mean": float(np.mean(kl)) if kl else float("nan")}
        for m in ("strict", "lenient"):
            e[m] = sum(r[m] for r in sel)
            e[f"within_three_of_full_{m}"] = e[m] >= fs[m] - 3
        e["within_three_of_full"] = e["lenient"] >= fs["lenient"] - 3 and e["strict"] >= fs["strict"] - 3
        out[f"{arm}@{keep}"] = e
    return out


def stage_b(http, dumps_dir, out_path, limit=60, keeps=KEEPS):
    meta, params, gate, items, sha = load_artifacts()
    rows = []
    partial = Path(str(out_path) + ".partial.jsonl")
    for it in items[:limit]:
        dump = load_dump(Path(dumps_dir) / it["id"])
        got = run_item(http, it, dump, meta, params, gate, keeps)
        rows += got
        with partial.open("a") as fh:
            for r in got:
                fh.write(json.dumps(r) + "\n")
        print(it["id"], "done", flush=True)
    res = {"task": "KVC-GDN-SCORER-REPLAY-1", "stage": "B", "pool_sha256": sha, "n_items": min(limit, len(items)),
           "n_predict": N_PREDICT, "n_probs": N_PROBS, "summary": summarise(rows), "rows": rows}
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res


def load_artifacts():
    meta, params = load_scorers(GS_DIR / "mlp_scorers_umax.npz")
    gate = kv_gate_scores(GS_DIR / "gate_heads.json")
    raw = POOL.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if not sha.startswith(POOL_SHA_PREFIX):
        raise SystemExit(f"pool sha {sha} != {POOL_SHA_PREFIX}...")
    items = json.loads(raw)
    if len(items) != 60 or any(k not in items[0] for k in ("id", "kind", "expected", "prefix", "suffix", "n")):
        raise SystemExit("pool schema")
    return meta, params, gate, items, sha


# ---- dry-run (synthetic, no GPU / HTTP) -------------------------------------------------------------------------
class FakeServer:
    """Minimal llama-server stand-in: deterministic logprobs, compaction shifts them; used by --dry-run and tests."""

    def __init__(self, expected):
        self.expected, self.compacted, self.snap = expected, False, {}

    def post(self, path, body):
        if path == "tokenize":
            return {"tokens": [ord(c) % 251 for c in body["content"]]}
        if path.startswith("slots/0?action=erase"):
            self.compacted = False
            return {}
        if path.startswith("slots/0?action=save"):
            self.snap[body["filename"]] = self.last_n
            return {"n_saved": self.last_n}
        if path.startswith("slots/0?action=restore"):
            if body["filename"] not in self.snap:
                raise RuntimeError("no snapshot")
            self.compacted = False
            return {"n_restored": self.snap[body["filename"]]}
        if path.startswith("slots/0?action=compact"):
            validate_payload(body, self.snap_n) if "keep_positions" in body else None
            self.compacted = True
            self.shift = 0.5 if body["keep_ratio"] < 0.8 else 0.1
            return {"n_evicted": 1}
        if path == "completion":
            p = body["prompt"]
            if body["n_predict"] == 1 and len(p) < 20 or isinstance(p, list) and body["n_predict"] == 1 and not body.get("n_probs"):
                self.last_n = len(p)
                self.snap_n = len(p)
                return {"content": "x", "timings": {"prompt_n": len(p)}}
            n_ans = len(self.expected) if body["n_predict"] > 1 else 1
            t0 = len(p)
            ans = list(self.expected) if not (self.compacted and self.shift > 0.3) else list("wrong!")
            steps = []
            for t in range(n_ans):
                base = {i: -1.0 - 0.3 * i for i in range(5)}
                if self.compacted:
                    base = {i: v - self.shift * ((i + t) % 3) for i, v in base.items()}
                steps.append({"id": ord(ans[t % len(ans)]), "token": ans[t % len(ans)], "logprob": -0.1,
                              "top_logprobs": [{"id": i, "token": str(i), "logprob": v} for i, v in base.items()]})
            self.last_n = t0
            return {"content": "".join(ans[:n_ans]), "completion_probabilities": steps, "timings": {"prompt_n": 1}}
        raise RuntimeError(path)


def synth_dump(rng, n, fp16=False):
    feats = np.stack([rng.uniform(0, 1, (n, N_HEADS)), -rng.uniform(0, 2, (n, N_HEADS)), rng.uniform(0, 3, (n, N_HEADS))], -1)
    feats = (np.broadcast_to(feats, (N_GDN, n, N_HEADS, 3)) * rng.uniform(0.5, 1.5, (N_GDN, 1, 1, 1))).astype(np.float32)
    return (feats.astype(np.float16) if fp16 else feats), rng.normal(size=(N_FULL, n)), rng.random((N_FULL, n, N_KV))


def dry_run():
    meta, params, gate, _items, sha = load_artifacts()
    assert meta["linear_layers"] and len(meta["linear_layers"]) == N_GDN and len(meta["full_layers"]) == N_FULL
    assert score_lenient is not None, "niah_scorer import failed"
    assert score_lenient("the number is 9838184.", "9838184") and not score_lenient("nope", "9838184")
    rng = np.random.default_rng(SEED)
    n = 96
    feats, ea, kn = synth_dump(rng, n)
    gs = gatesight_scores(feats.astype(np.float16), meta, params)
    assert gs.shape == (N_FULL, n, N_KV) and np.isfinite(gs).all() and (0 <= gs).all() and (gs <= 1).all()
    a = analyse(gs, ea, kn, N_SINK, N_RECENT)
    assert a["futility_rule"]["verdict"] in (futility_verdict(0.0), futility_verdict(1.0))
    fl, gt = pool_scores(gs, gate, "flat"), pool_scores(gs, gate, "gate")
    assert fl.shape == gt.shape == (n,)
    for keep in KEEPS:
        kp = make_keep_positions(fl, keep)
        assert len(kp) == round(keep * n)
        validate_payload(compact_payload(kp, n, keep), n)
        validate_payload(compact_payload(kp, n, keep, fl), n)
    try:
        validate_payload(compact_payload(kp[::-1], n, 0.5), n)
        raise AssertionError("bad payload accepted")
    except ValueError:
        pass
    ref = {1: -0.5, 2: -1.5, 3: -2.0}
    assert abs(topk_kl(ref, ref)) < 1e-12 and topk_kl(ref, {1: -2.0, 2: -1.5, 3: -0.5}) > 0
    # synthetic Stage B end-to-end through the fake server
    item = {"id": "niah-00", "kind": "niah", "expected": "ab", "prefix": "p" * n, "suffix": "q", "n": n}
    srv = FakeServer("ab")
    rows = run_item(srv, item, (feats, ea, kn, None, None), meta, params, gate)
    summ = summarise(rows)
    assert len(rows) == 1 + len(KEEPS) * len(ARMS) and "gatesight_gate@0.5" in summ
    print(f"DRY-RUN PASS: npz keys={KEYSET_SIZE} gate_heads={gate.shape} pool=60 sha256={sha[:16]}... "
          f"stage-A + stage-B synthetic ok (keep={list(KEEPS)}, arms={list(ARMS)}, model={MODEL_NAME})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--stage-b", action="store_true")
    ap.add_argument("--dumps-dir")
    ap.add_argument("--server", help="e.g. http://127.0.0.1:18315")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", default="kvc_gdn_replay.json")
    args = ap.parse_args(argv)
    if args.dry_run:
        dry_run()
        return 0
    if not args.dumps_dir or not (args.stage_a or args.stage_b):
        ap.error("--dumps-dir and one of --stage-a/--stage-b required unless --dry-run")
    if args.stage_a:
        meta, params, *_ = load_artifacts()
        res = stage_a(args.dumps_dir, meta, params)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(res["futility_rule"]["verdict"], res["futility_rule"]["value"])
    else:
        if not args.server:
            ap.error("--server required for --stage-b")
        res = stage_b(Http(args.server), args.dumps_dir, args.out, args.limit)
        print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
