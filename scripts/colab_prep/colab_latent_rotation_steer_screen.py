"""Offline entry point for latent steering."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import time  # noqa: E402

import colab_common as cc  # noqa: E402
import latent_steer_core as core  # noqa: E402
import build_latent_steer_dataset as bld  # noqa: E402

MANIFEST = HERE / "manifests" / "colab_latent_rotation_steer_screen.manifest.json"
DEFAULT_DATASET = HERE / "data" / "latent_steer_verifiable_tasks.json"
CLOCK = {"t0": None, "budget": 1.5}


def load_items(path=None):
    """Load tasks from --dataset, else DEFAULT_DATASET if present, else build in-memory (no checked-in JSON)."""
    if path:
        return json.loads(Path(path).read_text())
    if DEFAULT_DATASET.exists():
        return json.loads(DEFAULT_DATASET.read_text())
    return bld.build_dataset()


def format_prompt(tok, text):
    msgs = [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def arm_prompt(arm, item):
    if arm in ("T0", "L1", "L2", "L3", "L4"):
        return item["prompt"]
    if arm in ("T1", "L5"):
        return item["prompt"] + "\n\n" + item["dead_end_bullet"]
    if arm == "F":
        return (item["prompt"] + "\n\nPrevious failed attempt:\n" + item["trace_a_used"]
                + "\n\nAvoid the failed approach above and provide a correct solution.")
    raise cc.GateError(f"unknown arm {arm}")


def trace_prompt(item):
    return arm_prompt("F", item)


def _kill(**kw):
    core.check_kill_switch(time.time() - CLOCK["t0"], CLOCK["budget"], **kw)


def _prep(tok, texts):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok([format_prompt(tok, t) for t in texts], return_tensors="pt", padding=True, add_special_tokens=False)


def generate_batched(model, tok, prompts, steer_layer=None, steer_vecs=None, alpha=0.0,
                     max_new_tokens=384, batch_size=16, device="cuda:0"):
    import torch
    if steer_layer is not None and (steer_vecs is None or len(steer_vecs) != len(prompts)):
        raise cc.GateError("steer_vecs must align with prompts")
    flag = {"bad": False, "i": 0}
    norm_mod = getattr(model.model, "norm", None) or model.lm_head
    bad_hook = norm_mod.register_forward_hook(
        lambda m, i, o: flag.__setitem__("bad", flag["bad"] or not bool(torch.isfinite(o[0] if isinstance(o, tuple) else o).all())))
    handle = None
    if steer_layer is not None:
        vecs = torch.as_tensor(np_f32(steer_vecs))
        handle = model.model.layers[steer_layer].register_forward_hook(core.build_qwen4_steer_hook(
            lambda: vecs[flag["i"]:flag["i"] + batch_size], lambda: alpha))
    out = []
    try:
        for i in range(0, len(prompts), batch_size):
            flag["i"] = i
            enc = _prep(tok, prompts[i:i + batch_size]).to(device)
            t = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, use_cache=True, pad_token_id=tok.pad_token_id)
            wall = (time.time() - t) * 1000 / len(enc["input_ids"])
            _kill(nonfinite=flag["bad"])
            for b in range(len(enc["input_ids"])):
                ids = gen[b, enc["input_ids"].shape[1]:].tolist()
                for k, x in enumerate(ids):
                    if x in (tok.eos_token_id, tok.pad_token_id):
                        ids = ids[:k]
                        break
                pt = int(enc["attention_mask"][b].sum())
                out.append({"text": tok.decode(ids, skip_special_tokens=True), "prompt_tokens": pt,
                            "gen_tokens": len(ids), "total_tokens": pt + len(ids), "wall_ms": wall, "token_ids": ids})
            _kill()
    finally:
        bad_hook.remove()
        if handle:
            handle.remove()
    return out


def np_f32(x):
    import numpy as np
    return np.ascontiguousarray(x, dtype=np.float32)


def capture(model, tok, texts, layers, batch_size=4, device="cuda:0"):
    """Final-prompt-token residuals at all layers in one no_grad pass per batch -> {L: [N, D]}."""
    import numpy as np
    import torch
    stores = {L: [] for L in layers}
    hs = [model.model.layers[L].register_forward_hook(core.build_qwen4_capture_hook(stores[L])) for L in layers]
    try:
        for i in range(0, len(texts), batch_size):
            enc = _prep(tok, texts[i:i + batch_size]).to(device)
            with torch.no_grad():
                model(**enc, use_cache=False, logits_to_keep=1)
            _kill()
    finally:
        for h in hs:
            h.remove()
    return {L: torch.cat(v).float().numpy().astype(np.float32) for L, v in stores.items()}


def score(item, text):
    return {"pass_at_1": int(bool(bld.verify_response(item, text)["passed"])),
            "dead_end_rep": int(bool(bld.detect_dead_end_repetition(item, text)))}


def run_arm(model, tok, items, arm, layer=None, vecs=None, alpha=0.0, T0=None):
    gens = generate_batched(model, tok, [arm_prompt(arm, it) for it in items], layer, vecs, alpha)
    return [{"id": it["id"], **score(it, g["text"]), "total_tokens": g["total_tokens"], "text": g["text"][:400]}
            for it, g in zip(items, gens)], gens


def _mean(recs, k):
    return float(sum(r[k] for r in recs) / len(recs))


def split_items(items, t0_recs):
    """Prefer live-T0 failures; promote reserve failures; keep cal/eval disjoint."""
    by = {it["id"]: (it, r) for it, r in zip(items, t0_recs)}
    def pool(split):
        return [i for i in items if i["split"] == split]
    cal_d, eval_d, res = pool("cal"), pool("eval"), pool("reserve")
    failed = lambda it: not by[it["id"]][1]["pass_at_1"]  # noqa: E731
    rf = [it for it in res if failed(it)]
    def build(default, n):
        keep = [it for it in default if failed(it)]
        need = n - len(keep)
        promoted, rf[:] = rf[:need], rf[need:]
        keep += promoted
        keep += [it for it in default if not failed(it)][:n - len(keep)]
        return keep[:n]
    cal = build(cal_d, 40)
    ev = build(eval_d, 80)
    return cal, ev


def run_phase0a(args):
    import numpy as np
    import df2_colab_trainer as trainer
    CLOCK.update(t0=time.time(), budget=args.budget_g4h)
    items = load_items(args.dataset)
    cand = [t for t in items if t["split"] in ("cal", "eval", "reserve")]
    nodead = [t for t in items if t["split"] == "no_dead_end"]
    model, tok = trainer.load_target_model(core.MODEL_ID, "cuda:0")
    model.eval()
    layers = core.CANDIDATE_LAYERS
    # 3) identity check at layer 24 (alpha=0) vs plain T0
    print(f"[phase0a] loaded {core.MODEL_ID}; running L0 (alpha=0) identity check...", flush=True)
    first = [t for t in cand if t["split"] == "cal"][:4]
    ps = [arm_prompt("T0", t) for t in first]
    base = generate_batched(model, tok, ps)
    zero = generate_batched(model, tok, ps, 24, np.zeros((4, model.config.hidden_size), np.float32), 0.0)
    _kill(identity_mismatch=any(a["token_ids"] != b["token_ids"] for a, b in zip(base, zero)))
    print("[phase0a] L0 (alpha=0) == T0 bit-exact PASS! Running live T0 on 160 candidates...", flush=True)
    # 4) live T0 on all 160
    gens = generate_batched(model, tok, [arm_prompt("T0", t) for t in cand])
    t0_all = [{"id": t["id"], **score(t, g["text"]), "total_tokens": g["total_tokens"], "text": g["text"][:400]}
              for t, g in zip(cand, gens)]
    t0_by = {t["id"]: (r, g) for t, r, g in zip(cand, t0_all, gens)}
    cal, ev = split_items(cand, t0_all)
    n_live = 0
    for it in cal + ev:
        r, g = t0_by[it["id"]]
        live = not r["pass_at_1"]
        it["trace_a_used"] = g["text"] if live else it["attempt_a_trace"]
        it["trace_live"] = live
        n_live += live
    t0_cal = [t0_by[i["id"]][0] for i in cal]
    t0_ev = [t0_by[i["id"]][0] for i in ev]
    print(f"[phase0a] live T0 done ({(time.time()-CLOCK['t0'])/60:.1f}m): n_live_failed={n_live}/120, cal_rep={_mean(t0_cal, 'dead_end_rep'):.3f}, eval_rep={_mean(t0_ev, 'dead_end_rep'):.3f}", flush=True)
    # 5) capture
    h_task = {k: capture(model, tok, [i["prompt"] for i in grp], layers) for k, grp in (("cal", cal), ("eval", ev))}
    h_full = {k: capture(model, tok, [trace_prompt(i) for i in grp], layers) for k, grp in (("cal", cal), ("eval", ev))}
    sigma = {L: core.compute_layer_sigma(h_task["cal"][L]) for L in layers}
    d = {k: {L: core.compute_contrast_vectors(h_full[k][L], h_task[k][L]) for L in layers} for k in h_task}
    d_bar = {L: d["cal"][L].mean(axis=0) for L in layers}
    print(f"[phase0a] captured 5 layers ({(time.time()-CLOCK['t0'])/60:.1f}m); sigma={ {k: round(v, 3) for k, v in sigma.items()} }", flush=True)

    def unit_sigma(mat, L):
        return np.stack([core.normalize_to_sigma(r, 1.0, sigma[L]) for r in mat])
    # 6) calibration (cal only)
    sweep, t0_rep, t0_pass = [], _mean(t0_cal, "dead_end_rep"), _mean(t0_cal, "pass_at_1")

    def cal_score(L, a):
        recs, _ = run_arm(model, tok, cal, "L1", L, unit_sigma(d["cal"][L], L), a)
        s = (t0_rep - _mean(recs, "dead_end_rep")) + 0.5 * (_mean(recs, "pass_at_1") - t0_pass)
        sweep.append({"layer": L, "alpha": a, "score": s, "dead_end_rep": _mean(recs, "dead_end_rep"),
                      "pass_at_1": _mean(recs, "pass_at_1")})
        print(f"[cal] L={L} a={a} rep={_mean(recs, 'dead_end_rep'):.3f} pass={_mean(recs, 'pass_at_1'):.3f} score={s:.3f} ({(time.time()-CLOCK['t0'])/60:.1f}m)", flush=True)
        return s
    for L in layers:
        cal_score(L, 4.0)
    s1 = sorted(layers, key=lambda L: -next(x["score"] for x in sweep if x["layer"] == L and x["alpha"] == 4.0))
    for L in s1[:2]:
        for a in core.ALPHA_MULTIPLIERS:
            if a != 4.0:
                cal_score(L, a)
    best = max((x for x in sweep if x["layer"] in s1[:2]), key=lambda x: x["score"])
    L_star, a_star = best["layer"], best["alpha"]
    print(f"[phase0a] calibration winner: L_star={L_star} alpha_star={a_star}; running frozen n=80 8-arm eval...", flush=True)
    # 7) frozen eval
    d_ev = d["eval"][L_star]
    shuf, perm = core.make_shuffled_vectors(d_ev, 42)
    rnd = core.make_norm_matched_random(d_ev, 43)
    vec = {"L1": d_ev, "L2": np.tile(d_bar[L_star], (len(ev), 1)), "L3": shuf, "L4": rnd, "L5": d_ev}
    arms = {"T0": t0_ev}
    for arm in ("T1", "F"):
        arms[arm], _ = run_arm(model, tok, ev, arm)
        print(f"[eval] {arm}: rep={_mean(arms[arm], 'dead_end_rep'):.3f} pass={_mean(arms[arm], 'pass_at_1'):.3f} tok={_mean(arms[arm], 'total_tokens'):.1f} ({(time.time()-CLOCK['t0'])/60:.1f}m)", flush=True)
    for arm in ("L1", "L2", "L3", "L4", "L5"):
        arms[arm], _ = run_arm(model, tok, ev, arm, L_star, unit_sigma(vec[arm], L_star), a_star)
        print(f"[eval] {arm}: rep={_mean(arms[arm], 'dead_end_rep'):.3f} pass={_mean(arms[arm], 'pass_at_1'):.3f} tok={_mean(arms[arm], 'total_tokens'):.1f} ({(time.time()-CLOCK['t0'])/60:.1f}m)", flush=True)
    # 8) corruption control: no dead-end trace exists, so steer with the cal-mean contrast d_bar
    cvec = unit_sigma(np.tile(d_bar[L_star], (len(nodead), 1)), L_star)
    c_t0, _ = run_arm(model, tok, nodead, "T0")
    alpha_used, retried = a_star, False
    c_l1, _ = run_arm(model, tok, nodead, "L1", L_star, cvec, alpha_used)
    if _mean(c_l1, "pass_at_1") < _mean(c_t0, "pass_at_1") - 0.03:
        retried, alpha_used = True, a_star / 2
        c_l1, _ = run_arm(model, tok, nodead, "L1", L_star, cvec, alpha_used)
    gates = core.evaluate_phase0a_gates(arms, {"T0": c_t0, "L1": c_l1})
    # 9) outputs
    root = Path(args.out_dir)
    receipt = {"package": core.TASK_ID, "mode": "phase0a", "model": core.MODEL_ID, "gates": gates,
               "L_star": L_star, "alpha_star": a_star, "alpha_corruption_used": alpha_used,
               "corruption_retried_half_alpha": retried, "calibration_sweep": sweep,
               "n_live_t0_failed": n_live, "n_live_trace_a": n_live, "n_curated_trace_a": len(cal) + len(ev) - n_live,
               "cal_ids": [i["id"] for i in cal], "eval_ids": [i["id"] for i in ev], "sigma": sigma,
               "shuffle_permutation": perm, "elapsed_s": time.time() - CLOCK["t0"],
               "arm_means": {a: {k: _mean(r, k) for k in ("pass_at_1", "dead_end_rep", "total_tokens")} for a, r in arms.items()},
               "corruption_means": {"T0": _mean(c_t0, "pass_at_1"), "L1": _mean(c_l1, "pass_at_1")},
               "corruption_vector_note": "d_bar (cal-mean contrast) used; no dead-end trace for no_dead_end items",
               "arms": arms, "corruption": {"T0": c_t0, "L1": c_l1}}
    cc.write_atomic(root / "receipt.json", json.dumps(receipt, indent=1).encode())
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, d_eval=d_ev, d_cal=d["cal"][L_star], d_bar=d_bar[L_star], sigma=sigma[L_star])
    name = f"phase0a_vectors_L{L_star}.npz"
    cc.write_atomic(root / name, buf.getvalue())
    cc.write_atomic(root / "SHA256SUMS", "".join(f"{cc.sha256_file(root / n)}  {n}\n" for n in ("receipt.json", name)).encode())
    print(json.dumps({"verdict": gates["verdict"], "L_star": L_star, "alpha_star": a_star,
                      "failing": gates["failing_reasons"], "n_live_t0_failed": n_live,
                      "elapsed_h": round((time.time() - CLOCK["t0"]) / 3600, 3)}))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("dry_run", "phase0a"), default="dry_run")
    p.add_argument("--dataset")
    p.add_argument("--out-dir", default="latent-steer-output")
    p.add_argument("--budget-g4h", type=float, default=1.5)
    p.add_argument("--soft-prefix", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    m = json.loads(MANIFEST.read_text())
    core.enforce_phase0a_config({"budget_g4h": args.budget_g4h, "soft_prefix": args.soft_prefix,
                                 "layers": m["layers"], "arms": m["arms"]})
    if args.mode == "phase0a":
        cc.require_colab()
        return run_phase0a(args)
    import numpy as np
    d = core.compute_contrast_vectors(np.ones((4, 3)), np.zeros((4, 3)))
    shuffled, permutation = core.make_shuffled_vectors(d, 42)
    receipt = {"package": core.TASK_ID, "mode": "dry_run", "status": "PASS",
               "permutation": permutation, "norms_match": bool(np.allclose(
                   np.linalg.norm(d, axis=1), np.linalg.norm(shuffled, axis=1)))}
    root = Path(args.out_dir)
    path = root / "receipt.json"
    cc.write_atomic(path, json.dumps(receipt, indent=2).encode())
    cc.write_atomic(root / "SHA256SUMS", f"{cc.sha256_file(path)}  receipt.json\n".encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
