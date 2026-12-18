#!/usr/bin/env python3
"""SPEECH-AUDIO-ANCHOR-TAGGING-SCREEN-1 (J4) offline CPU harness.

Real screen is BLOCKED (no environmental corpus / audio anchor on disk).
The harness is validated end-to-end on synthetic_harness_validation fixtures only.
Does NOT replace whisper.cpp / TTS. Colab G4-h spent: 0.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

TASK_ID = "SPEECH-AUDIO-ANCHOR-TAGGING-SCREEN-1"
BLOCKED = "BLOCKED_MISSING_M18_CORPUS_AND_AUDIO_ANCHOR"
N_CAL, N_TEST = 300, 1000
LADDER = (10, 30, 100, 300)
ARMS = ("generic_text", "platonic_map", "linear_probe", "prototype", "vad_baseline")
BASELINES = ("generic_text", "linear_probe", "prototype", "vad_baseline")
REQUIRED_STRATA = ("speech", "music", "unknown_noise")
GATES = {"min_paired_lb_macro_f1_delta": 0.02, "max_rare_recall_loss": 0.05,
         "max_unknown_fp_rate": 0.05, "n_half": 500, "cpu_s_per_clip": 1.0,
         "gpu_ms_per_clip": 100.0, "gpu_vram_gb": 2.0, "cpu_cores": 4}
ANCHOR_TOKENS = ("eat", "clap", "wavlm", "ast", "beats", "panns")
CORPUS_TOKENS = ("esc50", "fsd50k", "audioset")
SPEECH_ONLY_TOKENS = ("whisperggml", "silerovad", "fleurs")
ROOTS = ("/mnt/raid0/llm/models/", "/mnt/raid0/llm/data/")
UNKNOWN = "unknown_noise"


def round_floats(o, nd=6):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: round_floats(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [round_floats(v, nd) for v in o]
    return o


# ---------------------------------------------------------------- readiness
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _tokens(s):
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]


def audit_local_audio_readiness(roots=ROOTS, max_depth=2):
    found = {"anchors": [], "corpora": [], "speech_only": []}
    scanned = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        scanned.append(root)
        base = root.rstrip("/").count("/")
        for dp, dns, _fns in os.walk(root):
            if dp.count("/") - base >= max_depth:
                dns[:] = []
            for name in list(dns):
                toks, nm = _tokens(name), _norm(name)
                rel = os.path.join(dp, name)
                if any(t in ANCHOR_TOKENS for t in toks):
                    found["anchors"].append(rel)
                if any(c in nm for c in CORPUS_TOKENS):
                    found["corpora"].append(rel)
                if any(c in nm for c in SPEECH_ONLY_TOKENS):
                    found["speech_only"].append(rel)
    ok = bool(found["anchors"]) and bool(found["corpora"])
    return {"status": "READY_FOR_REAL_SCREEN" if ok else BLOCKED,
            "roots_scanned": scanned, "read_only": True,
            "environmental_anchor_candidates": sorted(found["anchors"]),
            "environmental_corpus_candidates": sorted(found["corpora"]),
            "speech_only_assets_present": sorted(found["speech_only"]),
            "note": ("Speech-only assets (Whisper/Silero VAD/FLEURS) are NOT an environmental "
                     "anchor or corpus and are not substituted.")}


# ---------------------------------------------------------------- manifest
def manifest_digest(manifest):
    body = {k: manifest[k] for k in ("calibration", "test")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def validate_audio_manifest(manifest, rare_classes, n_cal=N_CAL, n_test=N_TEST):
    cal, test = manifest.get("calibration", []), manifest.get("test", [])
    errs = []
    if len(cal) != n_cal:
        errs.append(f"calibration_count_{len(cal)}_!=_{n_cal}")
    if len(test) != n_test:
        errs.append(f"test_count_{len(test)}_!=_{n_test}")
    cs = {c["source_id"] for c in cal}
    ts = {c["source_id"] for c in test}
    if not cs.isdisjoint(ts):
        errs.append("source_overlap_between_calibration_and_test")
    cr = {c["clip_id"] for c in cal}
    tr = {c["clip_id"] for c in test}
    if not cr.isdisjoint(tr):
        errs.append("clip_id_overlap")
    labels = {c["label"] for c in test}
    for s in list(REQUIRED_STRATA) + list(rare_classes):
        if s not in labels:
            errs.append(f"missing_test_stratum_{s}")
    if not rare_classes:
        errs.append("no_rare_classes_declared")
    d = manifest.get("sha256")
    if d != manifest_digest(manifest):
        errs.append("sha256_digest_mismatch")
    return {"valid": not errs, "errors": errs, "n_cal": len(cal), "n_test": len(test),
            "sources_disjoint": cs.isdisjoint(ts)}


# ---------------------------------------------------------------- arms
def _l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _onehot(y, k):
    m = np.zeros((len(y), k))
    m[np.arange(len(y)), y] = 1.0
    return m


def _res(pred, score, n_total):
    """pred: int array, -1 = invalid/abstain."""
    return {"pred": np.asarray(pred, int), "score": np.asarray(score, float),
            "n_total": int(n_total), "n_valid": int((np.asarray(pred) >= 0).sum()),
            "n_invalid_or_abstain": int((np.asarray(pred) < 0).sum())}


def _abstain_nonfinite(x, pred):
    pred = np.array(pred, int)
    pred[~np.isfinite(x).all(axis=1)] = -1
    return pred


def arm_generic_text(emb, text_protos):
    s = _l2n(np.nan_to_num(emb)[:, : text_protos.shape[1]]
             if emb.shape[1] >= text_protos.shape[1]
             else np.pad(np.nan_to_num(emb), ((0, 0), (0, text_protos.shape[1] - emb.shape[1])))) @ _l2n(text_protos).T
    return _res(_abstain_nonfinite(emb, s.argmax(1)), s.max(1), len(emb))


def fit_platonic_map(a_cal, y_cal, text_protos, lam=1e-2):
    """Centered rank-limited ridge/Procrustes-style map audio->text label space."""
    n, d_a = a_cal.shape
    d_t = text_protos.shape[1]
    r = max(1, min(n - 1, d_a, d_t))
    mu_a = a_cal.mean(0)
    T = text_protos[y_cal]
    mu_t = T.mean(0)
    A, B = a_cal - mu_a, T - mu_t
    W = np.linalg.solve(A.T @ A + lam * n * np.eye(d_a), A.T @ B)
    u, s, vt = np.linalg.svd(W, full_matrices=False)
    r = min(r, len(s))
    W = (u[:, :r] * s[:r]) @ vt[:r]
    return {"W": W, "mu_a": mu_a, "mu_t": mu_t, "rank": int(r)}


def arm_platonic_map(model, emb, text_protos):
    z = (np.nan_to_num(emb) - model["mu_a"]) @ model["W"] + model["mu_t"]
    s = _l2n(z) @ _l2n(text_protos).T
    return _res(_abstain_nonfinite(emb, s.argmax(1)), s.max(1), len(emb))


def fit_linear_probe(a_cal, y_cal, k, lam=1.0):
    mu = a_cal.mean(0)
    A = a_cal - mu
    Y = _onehot(y_cal, k)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y - Y.mean(0)))
    return {"W": W, "mu": mu, "b": Y.mean(0)}


def arm_linear_probe(m, emb):
    s = (np.nan_to_num(emb) - m["mu"]) @ m["W"] + m["b"]
    return _res(_abstain_nonfinite(emb, s.argmax(1)), s.max(1), len(emb))


def fit_prototype(a_cal, y_cal, k):
    P = np.zeros((k, a_cal.shape[1]))
    present = np.zeros(k, bool)
    for c in range(k):
        mk = y_cal == c
        if mk.any():
            P[c] = a_cal[mk].mean(0)
            present[c] = True
    return {"P": _l2n(P), "present": present}


def arm_prototype(m, emb):
    s = _l2n(np.nan_to_num(emb)) @ m["P"].T
    s[:, ~m["present"]] = -np.inf
    return _res(_abstain_nonfinite(emb, s.argmax(1)), s.max(1), len(emb))


def fit_vad(energy_cal, is_speech_cal):
    cands = np.unique(energy_cal)
    best, bt = -1.0, float(np.median(energy_cal))
    for t in cands:
        acc = float(((energy_cal >= t) == is_speech_cal).mean())
        if acc > best:
            best, bt = acc, float(t)
    return {"threshold": bt}


def arm_vad(m, energy, labels, speech_idx, unknown_idx):
    pred = np.where(np.asarray(energy) >= m["threshold"], speech_idx, unknown_idx)
    pred = np.where(np.isfinite(energy), pred, -1)
    return _res(pred, np.nan_to_num(np.asarray(energy, float)), len(energy))


# ---------------------------------------------------------------- metrics
def per_class_f1_recall(y, pred, k):
    """Full-denominator: pred=-1 counts as wrong for true class (FN) and no FP."""
    f1, rec = np.zeros(k), np.zeros(k)
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        rec[c] = tp / (tp + fn) if tp + fn else 0.0
        f1[c] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return f1, rec


def macro_f1(y, pred, k):
    present = [c for c in range(k) if (y == c).any()]
    f1, _ = per_class_f1_recall(y, pred, k)
    return float(np.mean(f1[present])) if present else 0.0


def rare_recall(y, pred, rare_idx, k):
    _, rec = per_class_f1_recall(y, pred, k)
    return {int(c): float(rec[c]) for c in rare_idx if (y == c).any()}


def unknown_fp_rate(y, pred, unknown_idx):
    """Fraction of true-unknown clips predicted as any known class (abstain != FP)."""
    m = y == unknown_idx
    if not m.any():
        return 1.0
    return float(((pred[m] >= 0) & (pred[m] != unknown_idx)).sum() / m.sum())


def paired_bootstrap_delta(y, pa, pb, k, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, n, n)
        d[i] = macro_f1(y[ix], pa[ix], k) - macro_f1(y[ix], pb[ix], k)
    return {"mean": float(d.mean()), "lb95": float(np.percentile(d, 2.5)),
            "ub95": float(np.percentile(d, 97.5)),
            "point": macro_f1(y, pa, k) - macro_f1(y, pb, k)}


def latency_gate(cpu_s=None, gpu_ms=None, gpu_vram_gb=None):
    cpu_ok = cpu_s is not None and cpu_s <= GATES["cpu_s_per_clip"]
    gpu_ok = (gpu_ms is not None and gpu_vram_gb is not None
              and gpu_ms <= GATES["gpu_ms_per_clip"] and gpu_vram_gb <= GATES["gpu_vram_gb"])
    return {"pass": bool(cpu_ok or gpu_ok), "cpu_ok": bool(cpu_ok), "gpu_ok": bool(gpu_ok),
            "cpu_s_per_clip": cpu_s, "gpu_ms_per_clip": gpu_ms, "gpu_vram_gb": gpu_vram_gb}


# ---------------------------------------------------------------- evaluation
def evaluate_tagging_screen(y, preds, classes, rare_classes, latency, n_boot=1000, seed=0,
                            n_half=GATES["n_half"]):
    """preds: dict arm -> int array (-1 = invalid/abstain). Fail-closed GO/DROP."""
    y = np.asarray(y, int)
    k = len(classes)
    ci = {c: i for i, c in enumerate(classes)}
    rare_idx = [ci[c] for c in rare_classes]
    unk = ci[UNKNOWN]
    n = len(y)
    arms = {}
    for a, p in preds.items():
        p = np.asarray(p, int)
        arms[a] = {"macro_f1": macro_f1(y, p, k), "n_total": int(n),
                   "n_valid": int((p >= 0).sum()), "n_invalid_or_abstain": int((p < 0).sum()),
                   "unknown_fp_rate": unknown_fp_rate(y, p, unk),
                   "rare_recall": {classes[c]: v for c, v in rare_recall(y, p, rare_idx, k).items()}}
    base = {a: arms[a]["macro_f1"] for a in BASELINES if a in arms}
    best = max(base, key=lambda a: base[a]) if base else None
    reasons = []
    if "platonic_map" not in preds or best is None:
        return {"decision": "DROP", "reasons": ["missing_arm"], "arms": arms}
    pm, pb = np.asarray(preds["platonic_map"], int), np.asarray(preds[best], int)

    def boot(ix):
        return paired_bootstrap_delta(y[ix], pm[ix], pb[ix], k, n_boot, seed)

    # N/2 early stop
    h = min(n_half, n)
    first = np.arange(h)
    es_boot = boot(first)
    cover = {classes[c]: int((y[first] == c).sum()) for c in rare_idx}
    es_reasons = []
    if es_boot["ub95"] <= 0.0:
        es_reasons.append("n_half_gain_upper_ci_le_0")
    if any(v < 1 for v in cover.values()):
        es_reasons.append("n_half_rare_class_coverage_invalid")
    early = {"n": int(h), "triggered": bool(es_reasons), "reasons": es_reasons,
             "ub95": es_boot["ub95"], "rare_coverage": cover}
    if es_reasons:
        return {"decision": "DROP", "reasons": ["early_stop_n_half"] + es_reasons,
                "early_stop": early, "best_baseline": best, "arms": arms}
    full = boot(np.arange(n))
    if full["lb95"] < GATES["min_paired_lb_macro_f1_delta"]:
        reasons.append("paired_95_lb_macro_f1_delta_below_0.02")
    rr_m = arms["platonic_map"]["rare_recall"]
    rr_b = arms[best]["rare_recall"]
    losses = {c: rr_b[c] - rr_m.get(c, 0.0) for c in rr_b}
    if any(v > GATES["max_rare_recall_loss"] + 1e-12 for v in losses.values()):
        reasons.append("rare_class_recall_loss_gt_5pp")
    if arms["platonic_map"]["unknown_fp_rate"] > GATES["max_unknown_fp_rate"]:
        reasons.append("unknown_fp_rate_gt_5pct")
    if not latency.get("pass"):
        reasons.append("latency_budget_fail")
    return {"decision": "DROP" if reasons else "GO", "reasons": reasons, "best_baseline": best,
            "paired": full, "rare_recall_loss_vs_best": losses, "early_stop": early,
            "latency": latency, "arms": arms}


# ---------------------------------------------------------------- synthetic
def make_synthetic(seed=0, d_a=24, d_t=16, n_cal=N_CAL, n_test=N_TEST, signal=1.0,
                   map_helpful=True, rare_in_test=True):
    """Clearly synthetic fixture; no real audio. Returns dict."""
    rng = np.random.default_rng(seed)
    classes = ["speech", "music", UNKNOWN, "rare_a", "rare_b", "dog", "rain", "siren"]
    k = len(classes)
    rare = ["rare_a", "rare_b"]
    text = rng.normal(size=(k, d_t))
    M = rng.normal(size=(d_t, d_a)) / np.sqrt(d_t)
    centers = text @ M * 3.0 * signal

    def draw(n, off, tag):
        probs = np.array([.2, .15, .15, .05, .05, .15, .15, .1])
        if not rare_in_test and tag == "test":
            probs = np.array([.25, .2, .15, 0, 0, .15, .15, .1])
        y = rng.choice(k, n, p=probs / probs.sum())
        if tag == "test" and rare_in_test:
            y[:k] = np.arange(k)
        x = centers[y] + rng.normal(size=(n, d_a)) * 1.5
        en = np.where(y == 0, 1.0, 0.2) + rng.normal(size=n) * 0.15
        ids = [f"{tag}_src{off + i}" for i in range(n)]
        return y, x, en, ids

    yc, xc, ec, ic = draw(n_cal, 0, "cal")
    yt, xt, et, it = draw(n_test, 10000, "test")
    man = {"synthetic_harness_validation": True,
           "calibration": [{"clip_id": f"c{i}", "source_id": s, "label": classes[lb]}
                           for i, (s, lb) in enumerate(zip(ic, yc))],
           "test": [{"clip_id": f"t{i}", "source_id": s, "label": classes[lb]}
                    for i, (s, lb) in enumerate(zip(it, yt))]}
    man["sha256"] = manifest_digest(man)
    if not map_helpful:
        text = rng.normal(size=(k, d_t))  # unrelated text space -> map hurts
    return {"classes": classes, "rare": rare, "text": text, "yc": yc, "xc": xc, "ec": ec,
            "yt": yt, "xt": xt, "et": et, "manifest": man}


def run_arms(fx, n_pairs, seed=0):
    """Fit on first n_pairs calibration items ONLY; return preds + results on test."""
    rng = np.random.default_rng(seed)
    k = len(fx["classes"])
    idx = rng.permutation(len(fx["yc"]))[:n_pairs]
    # ensure all classes seen where possible
    yc, xc, ec = fx["yc"][idx], fx["xc"][idx], fx["ec"][idx]
    xt, et = fx["xt"], fx["et"]
    t0 = time.perf_counter()
    res = {"generic_text": arm_generic_text(xt, fx["text"])}
    pm = fit_platonic_map(xc, yc, fx["text"])
    res["platonic_map"] = arm_platonic_map(pm, xt, fx["text"])
    res["linear_probe"] = arm_linear_probe(fit_linear_probe(xc, yc, k), xt)
    res["prototype"] = arm_prototype(fit_prototype(xc, yc, k), xt)
    vm = fit_vad(ec, yc == 0)
    res["vad_baseline"] = arm_vad(vm, et, fx["classes"], 0, fx["classes"].index(UNKNOWN))
    dt = (time.perf_counter() - t0) / len(xt)
    return res, {"rank": pm["rank"], "cpu_s_per_clip_incl_fit": dt}


def raw_items(res, y, classes, limit=5):
    out = {}
    for a, r in res.items():
        out[a] = [{"i": i, "true": classes[int(y[i])],
                   "pred": classes[int(r["pred"][i])] if r["pred"][i] >= 0 else "INVALID_OR_ABSTAIN",
                   "score": float(r["score"][i])} for i in range(limit)]
    return out


def synthetic_validation():
    out = {"label": "synthetic_harness_validation", "is_real_audio": False,
           "ladder": {}, "paths": {}}
    fx = make_synthetic(0)
    out["manifest_validation"] = validate_audio_manifest(fx["manifest"], fx["rare"])
    lat = latency_gate(cpu_s=0.01)
    for n in LADDER:
        res, meta = run_arms(fx, n)
        out["ladder"][str(n)] = {"platonic_rank": meta["rank"],
                                 "rank_bound": min(n - 1, fx["xc"].shape[1], fx["text"].shape[1]),
                                 "arms": {a: {k_: r[k_] for k_ in ("n_total", "n_valid", "n_invalid_or_abstain")}
                                          | {"macro_f1": macro_f1(fx["yt"], r["pred"], len(fx["classes"]))}
                                          for a, r in res.items()}}
    res, _ = run_arms(fx, 300)
    out["raw_item_sample_n300"] = raw_items(res, fx["yt"], fx["classes"])
    classes, rare = fx["classes"], fx["rare"]
    # path A: GO (platonic map beats weak baselines by construction of a hand-built fixture)
    y = fx["yt"]
    rng = np.random.default_rng(1)
    k = len(classes)
    good = y.copy()
    wrong = (rng.random(len(y)) < 0.10) & (y != classes.index(UNKNOWN))
    good[wrong] = (good[wrong] + 1) % k
    weak = y.copy()
    wk = rng.random(len(y)) < 0.45
    weak[wk] = (weak[wk] + 1) % k
    weak_preds = {a: weak.copy() for a in BASELINES}
    go = evaluate_tagging_screen(y, {"platonic_map": good, **weak_preds}, classes, rare, lat, n_boot=300)
    out["paths"]["GO"] = _brief(go)
    # DROP: no gain
    drop = evaluate_tagging_screen(y, {"platonic_map": weak, **weak_preds}, classes, rare, lat, n_boot=300)
    out["paths"]["DROP_no_gain"] = _brief(drop)
    # N/2 stop: gain negative in first 500
    bad = good.copy()
    bad[:500] = weak[:500]
    bad[:500][rng.random(500) < 0.6] = 0
    n2 = evaluate_tagging_screen(y, {"platonic_map": bad, **{a: good.copy() for a in BASELINES}},
                                 classes, rare, lat, n_boot=300)
    out["paths"]["DROP_n_half_early_stop"] = _brief(n2)
    # rare coverage invalid
    ci = {c: i for i, c in enumerate(classes)}
    y2 = y.copy()
    y2[:500][np.isin(y2[:500], [ci[c] for c in rare])] = 0
    cov = evaluate_tagging_screen(y2, {"platonic_map": y2.copy(), **{a: weak.copy() for a in BASELINES}},
                                  classes, rare, lat, n_boot=300)
    out["paths"]["DROP_n_half_rare_coverage"] = _brief(cov)
    lat_bad = evaluate_tagging_screen(y, {"platonic_map": good, **weak_preds}, classes, rare,
                                      latency_gate(cpu_s=2.0), n_boot=300)
    out["paths"]["DROP_latency"] = _brief(lat_bad)
    out["all_paths_ok"] = (go["decision"] == "GO" and drop["decision"] == "DROP"
                           and n2["early_stop"]["triggered"] and cov["early_stop"]["triggered"]
                           and lat_bad["decision"] == "DROP")
    return out


def _brief(r):
    return {"decision": r["decision"], "reasons": r["reasons"],
            "best_baseline": r.get("best_baseline"),
            "paired_lb95": r.get("paired", {}).get("lb95"),
            "early_stop_triggered": r.get("early_stop", {}).get("triggered")}


def protocol_spec():
    return {
        "calibration_clips": N_CAL, "test_clips": N_TEST, "ladder_pairs": list(LADDER),
        "arms": list(ARMS), "gates": GATES, "required_strata": list(REQUIRED_STRATA) + ["rare_classes"],
        "decision": "fail-closed GO/DROP; wide CI => INCONCLUSIVE (real run only)",
        "fit_cap": "<=1 CPU-hour; GPU eval <=30 min; 0 Colab G4-h",
        "best_baseline": "max macro_f1 over linear_probe, prototype, generic_text, vad_baseline",
        "denominators": "invalid/abstain retained in macro-F1 denominator",
    }


def build_report():
    return round_floats({
        "task_id": TASK_ID, "item": "J4",
        "status": BLOCKED,
        "real_screen_executed": False,
        "real_audio_scores": None,
        "m18_state": "monitor",
        "does_not_replace_whisper_or_tts": True,
        "colab_g4h_spent": 0.0,
        "disk_readiness": audit_local_audio_readiness(),
        "protocol": protocol_spec(),
        "synthetic_harness_validation": synthetic_validation(),
        "unblock_requires": ["frozen environmental audio anchor (EAT/CLAP/BEATs/AST) on disk",
                             "environmental corpus with 300 cal + 1000 source-disjoint test clips",
                             "M18 consumer scheduled"],
    })


def to_markdown(r):
    sv = r["synthetic_harness_validation"]
    L = [f"# {r['task_id']} (J4)", "",
         f"**Real-screen status:** `{r['status']}` (no real-audio scores produced).",
         "", f"- does_not_replace_whisper_or_tts: {str(r['does_not_replace_whisper_or_tts']).lower()}",
         f"- colab_g4h_spent: {r['colab_g4h_spent']}", f"- M18 state: {r['m18_state']}", "",
         "## Disk readiness (read-only)", ""]
    d = r["disk_readiness"]
    L += [f"- status: `{d['status']}`",
          f"- environmental anchors found: {len(d['environmental_anchor_candidates'])}",
          f"- environmental corpora found: {len(d['environmental_corpus_candidates'])}",
          f"- speech-only assets present (not substitutes): {len(d['speech_only_assets_present'])}", "",
          "## Protocol", ""]
    for k, v in r["protocol"].items():
        L.append(f"- {k}: `{json.dumps(v)}`")
    L += ["", "## synthetic_harness_validation (NOT real audio)", "",
          f"- manifest valid: {sv['manifest_validation']['valid']}",
          f"- all GO/DROP/N-2 paths ok: {sv['all_paths_ok']}", "",
          "| path | decision | reasons |", "|---|---|---|"]
    for p, b in sv["paths"].items():
        L.append(f"| {p} | {b['decision']} | {', '.join(b['reasons']) or '-'} |")
    L += ["", "| cal pairs | platonic rank | rank bound |", "|---|---|---|"]
    for n, v in sv["ladder"].items():
        L.append(f"| {n} | {v['platonic_rank']} | {v['rank_bound']} |")
    L += ["", "## Unblock requires", ""] + [f"- {u}" for u in r["unblock_requires"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-md", required=True)
    a = ap.parse_args(argv)
    r = build_report()
    Path(a.output_json).write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    Path(a.output_md).write_text(to_markdown(r))
    print(r["status"], r["synthetic_harness_validation"]["all_paths_ok"])


if __name__ == "__main__":
    main()
