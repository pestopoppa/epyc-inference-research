#!/usr/bin/env python3
"""COLAB-CATALYZED-FT-4B-PILOT-1 stage1 (Qwen3-1.7B) catalyzed-finetuning pilot.

Verified URLs (HTTP 200): github.com/ChenWu98/catalyzed-finetuning, HF models
Qwen/Qwen3-1.7B, datasets HuggingFaceFW/fineweb-edu (catalysis corpus),
openai/gsm8k (task), cais/mmlu + Salesforce/wikitext (retention).
Stages: 1 catalysis donor; 2 SFT on donor and on base; 3 FP32 delta transplant
onto exact matched base (K2: never graft onto a raw/different base); 4 lambda grid.
"""
import argparse
import hashlib
import json
import os
import sys
import time

BASE_MODEL = "Qwen/Qwen3-1.7B"
CORPUS = {"catalysis": "HuggingFaceFW/fineweb-edu (sample-10BT, streaming)",
          "task": "openai/gsm8k main train/test", "retention": "cais/mmlu all test + Salesforce/wikitext wikitext-2-raw-v1 test",
          "repo": "https://github.com/ChenWu98/catalyzed-finetuning"}
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
RECEIPT = "COLAB-CATALYZED-FT-4B-PILOT-1.stage1_1p7b.json"
GO_MIN_TASK_GAIN = 0.02      # best catalyzed point must beat base task acc by >=2pt
RET_TOL = 0.01               # retention may drop <=1pt vs base


class K2Error(ValueError):
    """Raw-base grafting / mismatched-base transplant forbidden."""


def _f32(x):
    """torch tensor -> .float(); otherwise a stdlib float32 array (no numpy needed)."""
    if hasattr(x, "float"):
        return x.float()
    from array import array
    return array("f", x)


def _sub(a, b):
    if hasattr(a, "float"):
        return a - b
    return type(a)("f", [x - y for x, y in zip(a, b)])


def _axpy(a, lam, d):
    """a + lam*d."""
    if hasattr(a, "float"):
        return a + lam * d
    return type(a)("f", [x + lam * y for x, y in zip(a, d)])


def config_hash(cfg):
    keep = {k: v for k, v in dict(cfg).items() if not k.startswith("_") and k not in ("transformers_version", "torch_dtype", "dtype")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()


def assert_k2(target_cfg, donor_cfg, target_id, donor_origin_id, target_sd=None, donor_sd=None):
    """Target must be the exact base the donor was derived from (same id, config hash, tensor names/shapes)."""
    if target_id != donor_origin_id:
        raise K2Error(f"K2: target {target_id!r} != donor origin {donor_origin_id!r} (raw-base grafting forbidden)")
    if config_hash(target_cfg) != config_hash(donor_cfg):
        raise K2Error("K2: architecture/config hash mismatch")
    if target_sd is not None and donor_sd is not None:
        if set(target_sd) != set(donor_sd):
            raise K2Error("K2: tensor name mismatch")
        for k in target_sd:
            if tuple(target_sd[k].shape) != tuple(donor_sd[k].shape):
                raise K2Error(f"K2: shape mismatch at {k}")


def extract_delta(w_cat_sft, w_cat):
    """delta = W_cat_sft.float() - W_cat.float() in FP32 (donor-relative, NOT base-relative)."""
    if w_cat_sft is w_cat:
        raise K2Error("delta of identical objects is vacuous")
    return {k: _sub(_f32(w_cat_sft[k]), _f32(w_cat[k])) for k in w_cat}


def transplant(w_base, delta, lam):
    """W_target(lam) = W_base.float() + lam*delta (FP32)."""
    if set(w_base) != set(delta):
        raise K2Error("K2: delta keys do not match target base")
    return {k: _axpy(_f32(w_base[k]), float(lam), delta[k]) for k in w_base}


def dominates(a, b):
    """a, b = (task, retention). a Pareto-dominates b."""
    return a[0] >= b[0] and a[1] >= b[1] and (a[0] > b[0] or a[1] > b[1])


def decide(base, direct, grid):
    """base/direct: {'task','retention'}; grid: {lam: {'task','retention'}} -> receipt decision dict."""
    pt = lambda d: (d["task"], d["retention"])
    cands = {l: p for l, p in grid.items() if float(l) > 0}
    dom = [l for l, p in cands.items() if dominates(pt(p), pt(direct))]
    ok = [l for l in dom if pt(cands[l])[0] - base["task"] >= GO_MIN_TASK_GAIN
          and pt(cands[l])[1] >= base["retention"] - RET_TOL]
    best = max(ok, key=lambda l: (cands[l]["task"], cands[l]["retention"]), default=None)
    return {"decision": "GO_4B" if best is not None else "NO_GO_4B", "best_lambda": best,
            "dominating_lambdas": sorted(dom, key=float),
            "rule": f"GO iff some lam>0 Pareto-dominates direct SFT AND task>=base+{GO_MIN_TASK_GAIN} AND retention>=base-{RET_TOL}"}


def pareto_table(base, direct, grid):
    rows = [("base", base), ("direct_sft", direct)] + [(f"cat_lam={l}", grid[l]) for l in sorted(grid, key=float)]
    pts = [(n, (p["task"], p["retention"])) for n, p in rows]
    out = ["| arm | task_acc | retention_acc | ppl | pareto_front |", "|---|---|---|---|---|"]
    for (n, p), (_, d) in zip(pts, rows):
        front = not any(dominates(q, p) for m, q in pts if m != n)
        out.append(f"| {n} | {p[0]:.4f} | {p[1]:.4f} | {d.get('ppl', float('nan')):.3f} | {'Y' if front else ''} |")
    return "\n".join(out)


def split_overlap(train_q, test_q):
    h = lambda s: hashlib.sha256(s.strip().lower().encode()).hexdigest()
    return len({h(q) for q in train_q} & {h(q) for q in test_q})


def dry_run(args):
    import random
    rnd = random.Random(args.seed)
    base_cfg = {"arch": "synthetic", "hidden": 4}
    names = ["w0", "w1"]
    mk = lambda: {n: [rnd.gauss(0, 1) for _ in range(4)] for n in names}
    wb = mk()
    wcat = {n: [x + rnd.gauss(0, .1) for x in v] for n, v in wb.items()}
    wcs = {n: [x + .5 for x in v] for n, v in wcat.items()}
    wds = {n: [x + .5 for x in v] for n, v in wb.items()}
    assert_k2(base_cfg, base_cfg, BASE_MODEL, BASE_MODEL)
    delta = extract_delta(wcs, wcat)
    base = {"task": .30, "retention": .60, "ppl": 20.0}
    direct = {"task": .50, "retention": .45, "ppl": 30.0}
    grid = {l: {"task": .30 + .2 * min(l, 1.0), "retention": .60 - .005 * l, "ppl": 20 + 4 * l} for l in LAMBDAS}
    return base, direct, grid, {"wd_norm": float(sum(abs(x) for v in delta.values() for x in v)), "wds_unused": len(wds)}


# ---------------------------------------------------------------- real path
def real_run(args, log):
    import random

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    base_model = getattr(args, "base_model", BASE_MODEL)
    tok = AutoTokenizer.from_pretrained(base_model)
    load = lambda: AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16).to(dev)
    gtr = load_dataset("openai/gsm8k", "main", split="train")
    gte = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n_task_eval))
    ov = split_overlap(gtr["question"], gte["question"])
    assert ov == 0, f"train/test overlap {ov}"
    mm = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=args.seed).select(range(args.n_ret_eval))
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(t for t in wt["text"] if t.strip())[:200000]

    def train(model, batches, lr, steps, tag):
        model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.01)
        toks = 0; t0 = time.time()
        for s in range(steps):
            ids, lab = next(batches)
            ids, lab = ids.to(dev), lab.to(dev)
            loss = model(input_ids=ids, labels=lab).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); toks += int((lab != -100).sum())
            if s % 10 == 0:
                log(f"[{tag}] step {s}/{steps} loss {loss.item():.4f} tok {toks} {time.time()-t0:.0f}s")
        model.eval(); model.gradient_checkpointing_disable(); model.config.use_cache = True
        return toks

    def cat_batches():
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        buf = []
        for ex in ds:
            buf += tok(ex["text"])["input_ids"] + [tok.eos_token_id]
            while len(buf) >= args.seq_len * args.bs:
                x = torch.tensor(buf[:args.seq_len * args.bs]).view(args.bs, args.seq_len); buf = buf[args.seq_len * args.bs:]
                yield x, x.clone()

    def sft_batches():
        rows = list(gtr); rnd = random.Random(args.seed)
        while True:
            rnd.shuffle(rows)
            for i in range(0, len(rows) - args.bs + 1, args.bs):
                enc = []
                for r in rows[i:i + args.bs]:
                    p = tok(f"Question: {r['question']}\nAnswer:")["input_ids"]
                    a = tok(" " + r["answer"])["input_ids"] + [tok.eos_token_id]
                    enc.append((p + a, [-100] * len(p) + a))
                L = min(max(len(e[0]) for e in enc), 512)
                ids = torch.full((args.bs, L), tok.pad_token_id or 0); lab = torch.full((args.bs, L), -100)
                for j, (x, y) in enumerate(enc):
                    x, y = x[:L], y[:L]; ids[j, :len(x)] = torch.tensor(x); lab[j, :len(y)] = torch.tensor(y)
                yield ids, lab

    @torch.no_grad()
    def evaluate(model):
        model.eval(); ok = 0
        orig_side = tok.padding_side
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tok.padding_side = "left"
        eval_bs = 32
        g_rows = list(gte)
        for i in range(0, len(g_rows), eval_bs):
            batch = g_rows[i:i + eval_bs]
            prompts = [f"Question: {r['question']}\nAnswer:" for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            in_len = enc.input_ids.shape[1]
            out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            for j, r in enumerate(batch):
                txt = tok.decode(out[j, in_len:], skip_special_tokens=True)
                gold = r["answer"].split("####")[-1].strip().replace(",", "")
                pred = txt.split("####")[-1].strip().replace(",", "").split(" ")[0].split("\n")[0] if "####" in txt else None
                ok += int(pred == gold)
        task = ok / len(g_rows)
        letters = [tok(" " + c)["input_ids"][-1] for c in "ABCD"]; rk = 0
        m_rows = list(mm)
        for i in range(0, len(m_rows), eval_bs):
            batch = m_rows[i:i + eval_bs]
            qs = [r["question"] + "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", r["choices"])) + "\nAnswer:" for r in batch]
            enc = tok(qs, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev)
            lg = model(**enc).logits[:, -1, :]
            preds = torch.argmax(lg[:, letters], dim=-1).tolist()
            for pred, r in zip(preds, batch):
                rk += int(pred == r["answer"])
        tok.padding_side = orig_side
        ids = tok(wt_text, return_tensors="pt").input_ids[0][:args.ppl_tokens]
        nll = 0.0; n = 0
        for i in range(0, len(ids) - 1, 1024):
            c = ids[i:i + 1025].unsqueeze(0).to(dev)
            if c.shape[1] < 2: break
            nll += model(input_ids=c, labels=c).loss.item() * (c.shape[1] - 1); n += c.shape[1] - 1
        return {"task": task, "retention": rk / len(m_rows), "ppl": float(torch.exp(torch.tensor(nll / n)))}

    cpu = lambda m: {k: v.detach().float().cpu() for k, v in m.state_dict().items()}
    m = load(); w_base = cpu(m); cfg = m.config.to_dict()
    log("eval base"); base = evaluate(m)
    cat_tokens = train(m, cat_batches(), args.catalysis_lr, args.catalysis_steps, "catalysis")
    w_cat = {k: v.detach().cpu() for k, v in m.state_dict().items()}   # bf16 donor
    log(f"catalysis tokens {cat_tokens}"); open(os.path.join(args.out, "stage1.done"), "w").close()
    sft_tokens_cat = train(m, sft_batches(), args.sft_lr, args.sft_steps, "sft_cat")
    w_cat_sft = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    del m; torch.cuda.empty_cache()
    d = load(); sft_tokens_dir = train(d, sft_batches(), args.sft_lr, args.sft_steps, "sft_direct")
    log("eval direct"); direct = evaluate(d); del d; torch.cuda.empty_cache()
    t = load(); assert_k2(t.config.to_dict(), cfg, base_model, base_model, t.state_dict(), w_cat)
    delta = extract_delta(w_cat_sft, w_cat)
    grid = {}
    for lam in LAMBDAS:
        tgt = transplant(w_base, delta, lam)
        t.load_state_dict({k: v.to(torch.bfloat16) for k, v in tgt.items()}, strict=True)
        grid[lam] = evaluate(t); log(f"lam {lam}: {grid[lam]}")
    return base, direct, grid, {"catalysis_tokens": cat_tokens, "sft_tokens_cat": sft_tokens_cat,
                                "sft_tokens_direct": sft_tokens_dir, "train_test_overlap": ov, "config_hash": config_hash(cfg)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="catalyzed_out")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--stage-tag", default="stage1_1p7b")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--catalysis-tokens", type=int, default=20_000_000)
    ap.add_argument("--catalysis-steps", type=int, default=None, help="overrides tokens; default tokens/(bs*seq_len)")
    ap.add_argument("--catalysis-lr", type=float, default=1e-7)
    ap.add_argument("--sft-steps", type=int, default=400)
    ap.add_argument("--sft-lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--n-task-eval", type=int, default=250)
    ap.add_argument("--n-ret-eval", type=int, default=500)
    ap.add_argument("--ppl-tokens", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.catalysis_steps is None:
        args.catalysis_steps = max(1, args.catalysis_tokens // (args.bs * args.seq_len))
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "pilot.log"), "a")  # noqa: SIM115

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    t0 = time.time()
    base, direct, grid, extra = dry_run(args) if args.dry_run else real_run(args, log)
    extra.setdefault("catalysis_tokens", 0 if args.dry_run else None)
    extra["catalysis_tokens_planned"] = args.catalysis_steps * args.bs * args.seq_len
    dec = decide(base, direct, grid)
    rec = {"id": f"COLAB-CATALYZED-FT-4B-PILOT-1.{args.stage_tag}", "dry_run": args.dry_run, "base_model": args.base_model,
           "sources": CORPUS, "lambdas": LAMBDAS, "base": base, "direct_sft": direct,
           "grid": {str(k): v for k, v in grid.items()}, "pareto_table_md": pareto_table(base, direct, grid),
           "args": vars(args), "extra": extra, "wall_s": round(time.time() - t0, 1), **dec}
    receipt_name = RECEIPT if args.stage_tag == "stage1_1p7b" else f"COLAB-CATALYZED-FT-4B-PILOT-1.{args.stage_tag}.json"
    path = os.path.join(args.out, receipt_name); tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2)
    os.replace(tmp, path)
    log(rec["pareto_table_md"]); log(f"DECISION {dec['decision']} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
