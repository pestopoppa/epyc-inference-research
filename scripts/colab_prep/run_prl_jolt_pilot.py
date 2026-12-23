"""COLAB-PRL-HARD-CODE-PILOT-1 runner: PRL vs JOLT+ vs naive privileged-SFT on 4B all-fail coding tasks.

Stdlib-only at import. torch / transformers / peft are imported lazily inside GPU functions so the pure
math, checkpoint and verdict logic can be unit-tested locally (see test_prl_jolt_pilot.py).

Colab upload set: run_prl_jolt_pilot.py, code_sandbox.py, prl_pilot_candidates.json,
distill_dwc_cdopd_trainer.py, colab_distill_dwc_cdopd.py, trident_free_running_gates.py.

Operator rulings enforced here (see evaluate_g1a_guard / screen_candidates):
  G1-A: raw 0.5 bits/tok row-mean-median floor applies to non-PRL external distillation; PRL self-teacher arms
        use the 3-part guard (base pass@8==0 on every train task; KL-drift monitor + leak<=5% hard kill;
        post-training full-vocab KLD + easy-retention check).
  D-1 : Phase-0 pass@8==0 screen (journal_all_fail first) -> >=240 tasks -> 200 train + >=40 holdout (SHA-256).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

# ------------------------------------------------------------------ constants
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
PHASE0, PHASE1, BASE_EVAL = "phase0_dataset.json", "phase1_smoke.json", "base_eval.json"
ARM_FILES = {"sft_priv": "arm_sft_priv.json", "prl": "arm_prl.json", "jolt_plus": "arm_jolt_plus.json"}
RECEIPT = "pilot_receipt.json"
ARM_ORDER = ("sft_priv", "prl", "jolt_plus")
SELF_TEACHER_ARMS = frozenset(ARM_ORDER)  # G1-A: all three use the privileged self-teacher construction

N_SAMPLES_SCREEN = 8
ROLLOUTS_PER_PROBLEM = 8  # matched budget: 8 x n_train rollouts per arm (1,600 at n_train=200)
BATCH_SIZE, MAX_NEW, TEMP, TOP_P = 32, 640, 0.8, 0.95
B_PROBLEMS = 8
LR, EPOCHS = 2e-5, 3
STUDENT_LORA = (32, 64)
TEACHER_LORA = (16, 32)
PRL_BETA, PRL_LAM, PRL_KAPPA, PRL_LOGP_B = 0.5, 1.0, 1.0, -2.0
TEACHER_KL_COEF, CLIP_EPS = 0.01, 0.2
BETA_T, BETA_S, ADV_CLIP = 0.001, 0.1, 5.0  # intake-4482 Table 3 (LCBv6), frozen
LEAK_MAX = 0.05
KLD_MAX_NATS = 0.05
EASY_MAX_REGRESSION_PP = -5.0
GO_MIN_LIFT_PP, GO_MIN_CI_LOW_PP = 10.0, 5.0
MIN_HOLDOUT = 40
N_EASY, N_GENERAL = 40, 30
SCORE_MAX_LEN = 2560
STUDENT_SUFFIX = "\n\nWrite a complete Python solution in a single ```python code block."
TEACHER_NOTE = ("\n\n[Private teacher context. Use it to reason, but your answer must read as an independent "
                "solution. Never mention or refer to this context, any hint, or any reference.]\n")


class WallClockExceeded(RuntimeError):
    pass


class PilotGateError(RuntimeError):
    pass


# ------------------------------------------------------------------ lazy modules
def _T():
    """The committed trainer module (346a5b63c); lives next to this file on Colab."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module("distill_dwc_cdopd_trainer")


def _sandbox():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module("code_sandbox")


# ------------------------------------------------------------------ pure helpers: JSON / clock
def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def read_json(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_done(out_dir, name):
    """Return checkpoint dict iff it exists and has done==True, else None."""
    rec = read_json(Path(out_dir) / name)
    return rec if isinstance(rec, dict) and rec.get("done") is True else None


class WallClock:
    def __init__(self, max_hours, clock=time.monotonic):
        self.max_s = max_hours * 3600.0
        self._clock, self.t0 = clock, clock()

    def elapsed_h(self):
        return (self._clock() - self.t0) / 3600.0

    def check(self, label=""):
        if self._clock() - self.t0 >= self.max_s:
            raise WallClockExceeded(f"max_wall_hours reached before '{label}' ({self.elapsed_h():.2f} h)")


def run_phase_if_needed(out_dir, name, fn, wall, label):
    """Skip when checkpoint is done; else check wall guard, run fn(), stamp done, persist."""
    rec = load_done(out_dir, name)
    if rec is not None:
        return rec, True
    wall.check(label)
    rec = fn()
    rec["done"] = True
    write_json(Path(out_dir) / name, rec)
    return rec, False


# ------------------------------------------------------------------ pure math
def group_centered_advantage(rewards, eps=1e-6):
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    if std <= eps:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


def prl_pedagogical_reward(r_test, g_jump, leaked):
    return float(r_test) * float(g_jump) * (0.0 if leaked else 1.0)


def _clip(x, c):
    return max(-c, min(c, x))


def jolt_teacher_token_advantages(adv, student_lp_on_T, teacher_lp_old, beta_T=BETA_T, clip=ADV_CLIP):
    """A_T(t) = adv + beta_T * (student_lp_on_T[t] - teacher_lp_old[t]); clipped."""
    n = min(len(student_lp_on_T), len(teacher_lp_old))
    return [_clip(adv + beta_T * (student_lp_on_T[t] - teacher_lp_old[t]), clip) for t in range(n)]


def jolt_student_token_advantages(adv, teacher_lp_on_S, student_lp_old, beta_S=BETA_S, clip=ADV_CLIP):
    """JOLT+: A_S(t) = beta_S * (teacher_lp_on_S[t] - student_lp_old[t]) + adv; clipped."""
    n = min(len(teacher_lp_on_S), len(student_lp_old))
    return [_clip(beta_S * (teacher_lp_on_S[t] - student_lp_old[t]) + adv, clip) for t in range(n)]


def jolt_plus_token_advantages(adv_T, student_lp_on_T, teacher_lp_old, adv_S, teacher_lp_on_S, student_lp_old,
                               beta_T=BETA_T, beta_S=BETA_S, clip=ADV_CLIP):
    return (jolt_teacher_token_advantages(adv_T, student_lp_on_T, teacher_lp_old, beta_T, clip),
            jolt_student_token_advantages(adv_S, teacher_lp_on_S, student_lp_old, beta_S, clip))


def jolt_step_kl(student_lp_old_list, teacher_lp_on_S_list):
    """Mean over all student tokens of (student_lp_old - teacher_lp_on_S): reverse-KL drift proxy."""
    tot = n = 0
    for s, t in zip(student_lp_old_list, teacher_lp_on_S_list):
        m = min(len(s), len(t))
        tot += sum(s[i] - t[i] for i in range(m))
        n += m
    return tot / n if n else 0.0


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def kld_stats_from_positions(kls):
    mean, p95 = (sum(kls) / len(kls), quantile(kls, 0.95)) if kls else (0.0, 0.0)
    ln2 = math.log(2)
    return {"mean_nats": mean, "p95_nats": p95, "mean_bits": mean / ln2, "p95_bits": p95 / ln2, "n_positions": len(kls)}


def nll_bits_summary(per_row_nll_nats):
    """G1-A telemetry: token-median and row-mean-median NLL in bits/token."""
    ln2 = math.log(2)
    rows = [[v / ln2 for v in r] for r in per_row_nll_nats if r]
    toks = [v for r in rows for v in r]
    return {"token_median_bits": statistics.median(toks) if toks else None,
            "row_mean_median_bits": statistics.median([sum(r) / len(r) for r in rows]) if rows else None,
            "n_rows": len(rows), "n_tokens": len(toks)}


def sha_key(task_id):
    return hashlib.sha256(str(task_id).encode("utf-8")).hexdigest()


def deterministic_train_holdout_split(ids, n_train):
    order = sorted(set(ids), key=lambda i: (sha_key(i), str(i)))
    train, holdout = order[:n_train], order[n_train:]
    if set(train) & set(holdout):
        raise PilotGateError("train/holdout overlap")
    return train, holdout


def task_id(t):
    return str(t.get("id") or t.get("qid") or t.get("task_id"))


def order_candidates(cands):
    """journal_all_fail tier first, stable within tiers."""
    return sorted(cands, key=lambda t: 0 if t.get("journal_all_fail") else 1)


# ------------------------------------------------------------------ paired stats
def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar on discordant pairs b (base-only wins), c (cand-only wins)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(base, cand, n_boot=5000, seed=42, alpha=0.05):
    n = len(base)
    if n == 0:
        return (0.0, 0.0)
    d = [int(bool(c)) - int(bool(b)) for b, c in zip(base, cand)]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (quantile(means, alpha / 2) * 100.0, quantile(means, 1 - alpha / 2) * 100.0)


def compute_paired_stats(base, cand, n_boot=5000, seed=42):
    if len(base) != len(cand):
        raise ValueError("paired vectors differ in length")
    n = len(base)
    b = sum(1 for x, y in zip(base, cand) if x and not y)
    c = sum(1 for x, y in zip(base, cand) if y and not x)
    lo, hi = paired_bootstrap_ci(base, cand, n_boot, seed)
    return {"n": n, "base_rate": sum(map(bool, base)) / n if n else 0.0,
            "cand_rate": sum(map(bool, cand)) / n if n else 0.0,
            "delta_pp": (sum(map(bool, cand)) - sum(map(bool, base))) / n * 100.0 if n else 0.0,
            "ci_low_pp": lo, "ci_high_pp": hi, "base_only": b, "cand_only": c, "mcnemar_p": mcnemar_exact_p(b, c)}


def vec(per_id, ids):
    return [bool(per_id[i]) for i in ids]


def arm_vs_base_stats(base_eval, arm_eval, ids_hold, ids_easy):
    return {"holdout_pass1": compute_paired_stats(vec(base_eval["holdout_pass1"], ids_hold), vec(arm_eval["holdout_pass1"], ids_hold)),
            "holdout_pass4": compute_paired_stats(vec(base_eval["holdout_pass4"], ids_hold), vec(arm_eval["holdout_pass4"], ids_hold)),
            "easy_pass1": compute_paired_stats(vec(base_eval["easy_pass1"], ids_easy), vec(arm_eval["easy_pass1"], ids_easy))}


def pairwise_stats(eval_a, eval_b, ids_hold, ids_easy):
    return {"holdout_pass1": compute_paired_stats(vec(eval_b["holdout_pass1"], ids_hold), vec(eval_a["holdout_pass1"], ids_hold)),
            "holdout_pass4": compute_paired_stats(vec(eval_b["holdout_pass4"], ids_hold), vec(eval_a["holdout_pass4"], ids_hold)),
            "easy_pass1": compute_paired_stats(vec(eval_b["easy_pass1"], ids_easy), vec(eval_a["easy_pass1"], ids_easy))}


# ------------------------------------------------------------------ G1-A guard + verdict
def evaluate_g1a_guard(*, self_teacher, all_train_base_fail, demo_leak_rate=None, kl_killed=False,
                       row_mean_median_nll_bits=None, kld_mean_nats=None, easy_delta_pp=None,
                       nll_floor_bits=0.5):
    """Option G1-A. Non-PRL external distillation: raw floor row_mean_median >= 0.5 bits/tok.
    PRL self-teacher arms: floor waived ONLY in favour of the 3-part guard."""
    out = {"self_teacher": bool(self_teacher), "reasons": []}
    if not self_teacher:
        ok = row_mean_median_nll_bits is not None and row_mean_median_nll_bits >= nll_floor_bits
        out.update(floor_applied=True, floor_ok=ok, passed=ok)
        if not ok:
            out["reasons"].append("raw_g1_floor_failed")
        return out
    p1 = bool(all_train_base_fail)
    p2 = (not kl_killed) and (demo_leak_rate is None or demo_leak_rate <= LEAK_MAX)
    p3_known = kld_mean_nats is not None and easy_delta_pp is not None
    p3 = p3_known and kld_mean_nats <= KLD_MAX_NATS and easy_delta_pp >= EASY_MAX_REGRESSION_PP
    if not p1:
        out["reasons"].append("part1_base_pass8_nonzero")
    if kl_killed:
        out["reasons"].append("part2_kl_drift_kill")
    if demo_leak_rate is not None and demo_leak_rate > LEAK_MAX:
        out["reasons"].append("part2_leak_gt_5pct")
    if p3_known and not p3:
        out["reasons"].append("part3_kld_or_easy_retention")
    out.update(floor_applied=False, part1=p1, part2=p2, part3=(p3 if p3_known else None),
               passed=p1 and p2 and (p3 if p3_known else True), part3_pending=not p3_known)
    return out


def arm_verdict(m):
    """m: {killed, stats{holdout_pass1,easy_pass1}, kld_mean_nats, holdout_leak_rate}."""
    reasons = []
    if m.get("killed"):
        return {"verdict": "DROP", "reasons": ["arm_killed"]}
    h, e = m["stats"]["holdout_pass1"], m["stats"]["easy_pass1"]
    if e["delta_pp"] < EASY_MAX_REGRESSION_PP:
        reasons.append(f"easy_regression {e['delta_pp']:.1f}pp < {EASY_MAX_REGRESSION_PP}pp")
    if m.get("kld_mean_nats") is None or m["kld_mean_nats"] > KLD_MAX_NATS:
        reasons.append(f"kld {m.get('kld_mean_nats')} > {KLD_MAX_NATS} nats")
    if m.get("holdout_leak_rate") is None or m["holdout_leak_rate"] > LEAK_MAX:
        reasons.append(f"leak {m.get('holdout_leak_rate')} > {LEAK_MAX}")
    if reasons:
        return {"verdict": "DROP", "reasons": reasons}
    if h["delta_pp"] >= GO_MIN_LIFT_PP and h["ci_low_pp"] >= GO_MIN_CI_LOW_PP:
        return {"verdict": "GO", "reasons": []}
    if h["delta_pp"] > 0 and h["ci_low_pp"] > 0:
        return {"verdict": "CONDITIONAL", "reasons": ["lift positive but below GO bar"]}
    return {"verdict": "DROP", "reasons": ["no significant hard-holdout lift"]}


def evaluate_pilot_verdict(arms):
    """arms: name -> metrics. Overall verdict = best of PRL / JOLT+ (sft_priv is the control)."""
    per = {k: arm_verdict(v) for k, v in arms.items()}
    rank = {"GO": 2, "CONDITIONAL": 1, "DROP": 0}
    cand = [k for k in ("prl", "jolt_plus") if k in per]
    if not cand:
        return {"verdict": "DROP", "best_arm": None, "per_arm": per}
    best = max(cand, key=lambda k: (rank[per[k]["verdict"]], arms[k]["stats"]["holdout_pass1"]["delta_pp"]))
    return {"verdict": per[best]["verdict"], "best_arm": best, "per_arm": per}


# ------------------------------------------------------------------ Phase 0 screening (pure orchestration)
def screen_candidates(cands, gen_fn, eval_fn, hint_fn, state, target=240, chunk=16, n_samples=N_SAMPLES_SCREEN,
                      save_fn=None, wall=None):
    """gen_fn(tasks)->list[list[str]] (n_samples each); eval_fn([(ans, task)])->[{passed, feedback}].
    state: {screened_ids, all_fail_tasks, n_screened}; resumable."""
    seen = set(state.setdefault("screened_ids", []))
    state.setdefault("all_fail_tasks", [])
    todo = [t for t in order_candidates(cands) if task_id(t) not in seen]
    for i in range(0, len(todo), chunk):
        if len(state["all_fail_tasks"]) >= target:
            break
        if wall is not None:
            wall.check("phase0_screen")
        part = todo[i:i + chunk]
        gens = gen_fn(part)
        pairs = [(a, t) for t, g in zip(part, gens) for a in g]
        res = eval_fn(pairs)
        for k, t in enumerate(part):
            r = res[k * n_samples:(k + 1) * n_samples]
            state["screened_ids"].append(task_id(t))
            if r and not any(x["passed"] for x in r):
                fb = [x.get("feedback", "") for x in r if x.get("feedback")]
                state["all_fail_tasks"].append({**t, "id": task_id(t), "base_pass_count": 0, "n_samples": len(r),
                                                "privileged_context": hint_fn(t, fb[:2])})
                if len(state["all_fail_tasks"]) >= target:
                    break
        state["n_screened"] = len(state["screened_ids"])
        print(f"[phase0] screened={state['n_screened']}/{len(cands)} all_fail={len(state['all_fail_tasks'])}/{target}", flush=True)
        if save_fn:
            save_fn(state)
    return state


def build_dataset(state, data, n_train, seed):
    tasks = {task_id(t): t for t in state["all_fail_tasks"]}
    if len(tasks) < n_train + MIN_HOLDOUT:
        raise PilotGateError(f"INSUFFICIENT_ALL_FAIL: {len(tasks)} < {n_train}+{MIN_HOLDOUT}")
    tr, ho = deterministic_train_holdout_split(list(tasks), n_train)
    if any(tasks[i].get("base_pass_count", 1) != 0 for i in tr):
        raise PilotGateError("G1-A part 1 violated: train task with base pass@8 != 0")
    easy = [{**t, "id": task_id(t)} for t in data.get("easy_retention", [])][:N_EASY]
    gen = [g if isinstance(g, str) else (g.get("prompt") or g.get("text")) for g in data.get("general_kld_prompts", [])][:N_GENERAL]
    return {"train_tasks": [tasks[i] for i in tr], "holdout_tasks": [tasks[i] for i in ho], "easy_tasks": easy,
            "general_prompts": gen, "n_screened": state.get("n_screened"), "seed": seed,
            "g1a_part1_all_train_base_pass8_zero": True, "overlap": 0}


# ------------------------------------------------------------------ prompts
def student_prompt(task):
    return task["prompt"] + STUDENT_SUFFIX


def teacher_prompt(task):
    return task["prompt"] + STUDENT_SUFFIX + TEACHER_NOTE + task["privileged_context"]


def is_leaked(text):
    return bool(_T().detect_prl_shortcut_leak(text)["leaked"])


def leak_rate(texts):
    return sum(map(is_leaked, texts)) / len(texts) if texts else 0.0


def score_texts(pairs, max_workers=8, timeout=4.0):
    if not pairs:
        return []
    return _sandbox().evaluate_batch(pairs, max_workers=max_workers, timeout=timeout)


# ------------------------------------------------------------------ GPU: model + generation
def load_model(model_id=MODEL_ID):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map={"": 0})
    model.eval()
    return model, tok


def _dev(m):
    b = m.get_base_model() if hasattr(m, "get_base_model") else m
    return b.lm_head.weight.device


def chat_text(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def generate(model, tok, user_prompts, n=1, sample=True, max_new=MAX_NEW, batch_size=BATCH_SIZE):
    """Returns list (per prompt) of list of (text, finished). Length-sorted left-padded batches."""
    import torch
    model.eval()
    items = [(i, chat_text(tok, p)) for i, p in enumerate(user_prompts) for _ in range(n)]
    items.sort(key=lambda x: len(x[1]))
    out = [[] for _ in user_prompts]
    eos = tok.eos_token_id
    for s in range(0, len(items), batch_size):
        b = items[s:s + batch_size]
        enc = tok([t for _, t in b], return_tensors="pt", padding=True, add_special_tokens=False).to(_dev(model))
        kw = {"max_new_tokens": max_new, "pad_token_id": tok.pad_token_id, "eos_token_id": eos, "use_cache": True}
        kw.update({"do_sample": True, "temperature": TEMP, "top_p": TOP_P, "top_k": 0} if sample else
                  {"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
        with torch.no_grad():
            g = model.generate(**enc, **kw)
        new = g[:, enc["input_ids"].shape[1]:]
        for (i, _), row in zip(b, new):
            ids = row.tolist()
            fin = eos in ids
            if fin:
                ids = ids[:ids.index(eos)]
            out[i].append((tok.decode(ids, skip_special_tokens=True), fin))
    return out


def _fit(p, a, max_len):
    if len(p) + len(a) <= max_len:
        return p, a
    keep_a = min(len(a), 640)
    p = p[-(max_len - keep_a):] if len(p) > max_len - keep_a else p
    return p, a[:max_len - len(p)]


def score_sequence_logprobs(model, tok, prompt_text, answer_text, max_len=1536, with_grad=False):
    """Per-token logp(y_t) and top1_logp_t over ANSWER tokens only (lm_head applied to answer hidden states only).
    argmax_gap_t = max(0, top1_logp_t - logp_t); nll_t = -logp_t. Tensors if with_grad else python lists."""
    import torch
    p = tok(prompt_text, add_special_tokens=False)["input_ids"]
    a = tok(answer_text, add_special_tokens=False)["input_ids"]
    p, a = _fit(p, a, max_len)
    if not a or not p:
        return {"logp": [], "top1_logp": [], "n": 0}
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    x = torch.tensor([p + a], device=_dev(model))
    with (contextlib.nullcontext() if with_grad else torch.no_grad()):
        h = base.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p) - 1:-1]
        logits = base.lm_head(h).float()
        lse = torch.logsumexp(logits, -1)
        lp = logits.gather(-1, torch.tensor(a, device=logits.device)[:, None])[:, 0] - lse
        top1 = logits.max(-1).values - lse
    if with_grad:
        return {"logp": lp, "top1_logp": top1.detach(), "n": len(a)}
    return {"logp": lp.tolist(), "top1_logp": top1.tolist(), "n": len(a)}


def answer_text(text, finished=True):
    return text + ("<|im_end|>" if finished else "")


def base_ctx(model):
    return model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()


def argmax_gaps(sc):
    return [max(0.0, top1 - lp) for top1, lp in zip(sc["top1_logp"], sc["logp"])]


def attach_lora(model, r, alpha, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=_T().LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def make_opt(pm, lr=LR):
    import torch
    return torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


def lr_at(step, total, lr, warm_frac=0.05):
    warm = max(1, int(warm_frac * total))
    if step < warm:
        return lr * (step + 1) / warm
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))


def opt_step(pm, opt, step, total, lr=LR):
    import torch
    for g in opt.param_groups:
        g["lr"] = lr_at(step, total, lr)
    torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)


# ------------------------------------------------------------------ GPU: full-vocab KLD
def build_base_general_cache(model, tok, prompts, max_new=64):
    import torch
    gens = generate(model, tok, prompts, n=1, sample=False, max_new=max_new)
    cache = []
    for pr, g in zip(prompts, gens):
        p_ids = tok(chat_text(tok, pr), add_special_tokens=False)["input_ids"]
        c_ids = tok(g[0][0], add_special_tokens=False)["input_ids"][:max_new]
        if not c_ids:
            continue
        x = torch.tensor([p_ids + c_ids], device=_dev(model))
        with torch.no_grad():
            lg = model(input_ids=x, use_cache=False).logits[0, len(p_ids) - 1:-1].float()
            cache.append({"prompt_ids": p_ids, "cont_ids": c_ids, "logp": torch.log_softmax(lg, -1).cpu()})
    return cache


def compute_full_vocab_kld(base_logits_list, cand_model, tok, prompts, max_new=64):
    """Exact KL(P_base || P_cand) over full vocab at every position of base-generated continuations."""
    import torch
    if len(base_logits_list) > len(prompts):
        raise ValueError("cache longer than prompts")
    kls = []
    for e in base_logits_list:
        T = min(len(e["cont_ids"]), max_new)
        x = torch.tensor([e["prompt_ids"] + e["cont_ids"][:T]], device=_dev(cand_model))
        with torch.no_grad():
            lg = cand_model(input_ids=x, use_cache=False).logits[0, len(e["prompt_ids"]) - 1:-1].float()
            cl = torch.log_softmax(lg, -1)
            bl = e["logp"][:T].to(cl.device)
            kls.extend((bl.exp() * (bl - cl)).sum(-1).tolist())
    return kld_stats_from_positions(kls)


# ------------------------------------------------------------------ GPU: evaluation
def eval_pass(model, tok, tasks, sample_n=0):
    """sample_n=0 -> greedy pass@1 ; sample_n=k -> pass@k (any of k temp-sampled). Returns ({id: bool}, texts)."""
    gens = generate(model, tok, [student_prompt(t) for t in tasks], n=max(1, sample_n), sample=bool(sample_n))
    pairs = [(a, t) for t, g in zip(tasks, gens) for a, _ in g]
    res = score_texts(pairs)
    k = max(1, sample_n)
    ok = {task_id(t): any(r["passed"] for r in res[i * k:(i + 1) * k]) for i, t in enumerate(tasks)}
    return ok, [g[0][0] for g in gens]


def full_eval(model, tok, ds, base_cache, with_kld=True):
    h1, h_txt = eval_pass(model, tok, ds["holdout_tasks"], 0)
    h4, _ = eval_pass(model, tok, ds["holdout_tasks"], 4)
    e1, _ = eval_pass(model, tok, ds["easy_tasks"], 0)
    rec = {"holdout_pass1": h1, "holdout_pass4": h4, "easy_pass1": e1, "holdout_leak_rate": leak_rate(h_txt)}
    if with_kld:
        rec["general_kld"] = compute_full_vocab_kld(base_cache, model, tok, ds["general_prompts"])
        rec["kld_mean_nats"] = rec["general_kld"]["mean_nats"]
    return rec


def midpoint_check(model, tok, ds, base_eval, label, step):
    h1, _ = eval_pass(model, tok, ds["holdout_tasks"], 0)
    ids = [task_id(t) for t in ds["holdout_tasks"]]
    cur = sum(h1[i] for i in ids) / len(ids)
    base = sum(base_eval["holdout_pass1"][i] for i in ids) / len(ids)
    return {"label": label, "step": step, "holdout_pass1": cur, "base_holdout_pass1": base,
            "lift_pp": (cur - base) * 100.0, "futility_flag": cur <= base}


# ------------------------------------------------------------------ GPU: student SFT (arms C and A)
def demo_nll_stats(model, tok, demos):
    """NLL (nats) of demos under the frozen base WITHOUT c; returns per-row lists."""
    rows = []
    with base_ctx(model):
        for d in demos:
            sc = score_sequence_logprobs(model, tok, chat_text(tok, student_prompt(d["task"])), answer_text(d["text"]), SCORE_MAX_LEN)
            rows.append([-v for v in sc["logp"]])
    return rows


def train_student(model, tok, demos, weighted, seed, wall, monitor=None, mid_cb=None, epochs=EPOCHS, bsz=B_PROBLEMS):
    """(x -> demo) CE without c. weighted=True -> prl_surprisal_weights + JoltKlDriftMonitor vs frozen base."""
    import torch
    T = _T()
    pm = attach_lora(model, STUDENT_LORA[0], STUDENT_LORA[1], seed)
    opt, rng = make_opt(pm), random.Random(seed)
    spe = math.ceil(len(demos) / bsz)
    total, step, mids, killed = spe * epochs, 0, [], False
    base_lp = {}
    losses = []
    pm.train()
    for ep in range(epochs):
        order = list(range(len(demos)))
        rng.shuffle(order)
        for s in range(spe):
            wall.check(f"student_train_step_{step}")
            batch = order[s * bsz:(s + 1) * bsz]
            step_s, step_b = [], []
            for di in batch:
                d = demos[di]
                ptxt = chat_text(tok, student_prompt(d["task"]))
                sc = score_sequence_logprobs(pm, tok, ptxt, answer_text(d["text"]), SCORE_MAX_LEN, with_grad=True)
                if sc["n"] == 0:
                    continue
                nll = -sc["logp"]
                if weighted:
                    w = torch.tensor(T.prl_surprisal_weights(nll.detach().tolist(), PRL_KAPPA, PRL_LOGP_B), device=nll.device, dtype=nll.dtype)
                    loss = (nll * w).mean() / len(batch)
                else:
                    loss = nll.mean() / len(batch)
                loss.backward()
                losses.append(float(loss.detach()) * len(batch))
                if monitor is not None:
                    if di not in base_lp:
                        with base_ctx(pm):
                            base_lp[di] = score_sequence_logprobs(pm, tok, ptxt, answer_text(d["text"]), SCORE_MAX_LEN)["logp"]
                    step_s.append([-v for v in nll.detach().tolist()])
                    step_b.append(base_lp[di])
            opt_step(pm, opt, step, total)
            if monitor is not None and step_s:
                monitor.record_step(step, jolt_step_kl(step_s, step_b))  # student-vs-frozen-base reverse-KL drift
                if monitor.killed:
                    killed = True
                    break
            step += 1
            if mid_cb is not None and step == total // 2:  # ~epoch 1.5
                mids.append(mid_cb(pm, step))
                pm.train()
        if killed:
            break
    pm.eval()
    return pm, {"total_steps": total, "steps_run": step, "killed": killed, "losses_tail": losses[-10:],
                "midpoint": mids, "kl_drift": monitor.summary() if monitor else None,
                "kl_drift_history": list(monitor.history) if monitor else None}


def save_adapter(pm, out_dir, name):
    d = Path(out_dir) / name
    pm.save_pretrained(str(d))
    return str(d)


# ------------------------------------------------------------------ GPU: arm C
def run_arm_sft_priv(model, tok, ds, base_cache, base_eval, out_dir, seed, wall):
    t0 = time.monotonic()
    train = ds["train_tasks"]
    gens = generate(model, tok, [teacher_prompt(t) for t in train], n=ROLLOUTS_PER_PROBLEM, sample=True)
    pairs = [(a, t) for t, g in zip(train, gens) for a, _ in g]
    res = score_texts(pairs)
    rolls = [{"task": t, "text": a, "passed": r["passed"], "fin": f}
             for (t, g), rs in zip(zip(train, gens), [res[i * ROLLOUTS_PER_PROBLEM:(i + 1) * ROLLOUTS_PER_PROBLEM] for i in range(len(train))])
             for (a, f), r in zip(g, rs)]
    passing = [r for r in rolls if r["passed"]]
    demos = list(passing)  # R==1; sft_priv is the control: leaked demos are KEPT (that's the point)
    print(f"[arm_sft_priv] rollouts={len(rolls)} passing={len(passing)}", flush=True)
    rate = leak_rate([r["text"] for r in passing])
    stats = nll_bits_summary(demo_nll_stats(model, tok, demos)) if demos else {}
    rec = {"arm": "sft_priv", "rollouts": len(rolls), "n_pass": len(passing), "n_demos": len(demos),
           "demo_leak_rate": rate, "nll_bits_vs_base": stats}
    if not demos:
        return {**rec, "killed": True, "kill_reason": "no_passing_demos"}
    pm, tr = train_student(model, tok, demos, False, seed, wall)
    rec.update(train=tr, adapter=save_adapter(pm, out_dir, "arm_sft_priv_lora"))
    rec["eval"] = full_eval(pm, tok, ds, base_cache)
    pm.unload()
    rec.update(killed=False, elapsed_s=time.monotonic() - t0)
    return rec


# ------------------------------------------------------------------ GPU: arm A (PRL)
def run_teacher_rl(model, tok, ds, seed, wall):
    """Step 1: teacher LoRA(r16) given (x,c); 1 pass over train, B=8, G=4 -> 25 steps / 800 rollouts."""
    import torch
    T = _T()
    train, G = ds["train_tasks"], 4
    pm = attach_lora(model, TEACHER_LORA[0], TEACHER_LORA[1], seed)
    opt = make_opt(pm)
    n_steps = math.ceil(len(train) / B_PROBLEMS)
    log, n_roll = [], 0
    for step in range(n_steps):
        wall.check(f"teacher_rl_step_{step}")
        probs = train[step * B_PROBLEMS:(step + 1) * B_PROBLEMS]
        gens = generate(pm, tok, [teacher_prompt(t) for t in probs], n=G, sample=True)
        res = score_texts([(a, t) for t, g in zip(probs, gens) for a, _ in g])
        n_roll += len(res)
        items, rewards = [], []
        for pi, (t, g) in enumerate(zip(probs, gens)):
            rs = []
            for gi, (a, f) in enumerate(g):
                r_test = 1.0 if res[pi * G + gi]["passed"] else 0.0
                leaked = is_leaked(a)
                gj = 0.0
                if r_test:
                    with base_ctx(pm):
                        sc = score_sequence_logprobs(pm, tok, chat_text(tok, student_prompt(t)), answer_text(a, f), SCORE_MAX_LEN)
                    gj = T.prl_g_jump_score(argmax_gaps(sc), PRL_BETA, PRL_LAM)["g_jump"]
                rs.append(prl_pedagogical_reward(r_test, gj, leaked))
                items.append((t, a, f))
            rewards.append(rs)
        advs = [group_centered_advantage(rs) for rs in rewards]
        flat_adv = [x for a in advs for x in a]
        active = [i for i, a in enumerate(flat_adv) if abs(a) > 0]
        for i in active:
            t, a, f = items[i]
            ptxt = chat_text(tok, teacher_prompt(t))
            sc = score_sequence_logprobs(pm, tok, ptxt, answer_text(a, f), SCORE_MAX_LEN, with_grad=True)
            if sc["n"] == 0:
                continue
            lp = sc["logp"]
            ratio = torch.exp(lp - lp.detach())  # single update per batch => on-policy; clipped surrogate kept for fidelity
            A = flat_adv[i]
            surr = torch.minimum(ratio * A, torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A)
            with base_ctx(pm):
                blp = score_sequence_logprobs(pm, tok, ptxt, answer_text(a, f), SCORE_MAX_LEN)["logp"]
            r_kl = (torch.tensor(blp, device=lp.device, dtype=lp.dtype) - lp).clamp(-10.0, 10.0)
            kl = (torch.exp(r_kl) - r_kl - 1.0).mean()  # Schulman unbiased k3 KL estimator
            (-(surr.mean()) / len(active) + TEACHER_KL_COEF * kl / len(active)).backward()
        if active:
            opt_step(pm, opt, step, n_steps)
        flat_r = [x for r in rewards for x in r]
        print(f"[prl_teacher_rl] step={step + 1}/{n_steps} mean_r={sum(flat_r) / len(flat_r):.4f} active={len(active)}", flush=True)
        log.append({"step": step, "mean_r_ped": sum(flat_r) / len(flat_r), "n_active": len(active),
                    "frac_r_gt0": sum(1 for x in flat_r if x > 0) / len(flat_r)})
    return pm, {"steps": n_steps, "rollouts": n_roll, "log": log}


def run_arm_prl(model, tok, ds, base_cache, base_eval, out_dir, seed, wall, futility_abort=False):
    t0 = time.monotonic()
    train, T = ds["train_tasks"], _T()
    tpm, rl = run_teacher_rl(model, tok, ds, seed, wall)
    # Step 2: demo sweep, 4 rollouts/problem
    gens = generate(tpm, tok, [teacher_prompt(t) for t in train], n=4, sample=True)
    res = score_texts([(a, t) for t, g in zip(train, gens) for a, _ in g])
    allr = [{"task": t, "text": a, "fin": f, "passed": res[i * 4 + j]["passed"]}
            for i, (t, g) in enumerate(zip(train, gens)) for j, (a, f) in enumerate(g)]
    passing = [r for r in allr if r["passed"]]
    demo_leak = leak_rate([r["text"] for r in passing])
    demos = [r for r in passing if not is_leaked(r["text"])]
    print(f"[arm_prl] demo_rollouts={len(allr)} passing={len(passing)} demos={len(demos)} leak={demo_leak:.4f}", flush=True)
    tpm.unload()  # back to the pristine frozen base
    rec = {"arm": "prl", "rollouts": rl["rollouts"] + len(allr), "teacher_rl": rl, "n_demo_rollouts": len(allr),
           "n_pass": len(passing), "n_demos": len(demos), "raw_prefilter_leak_rate_all_rollouts": leak_rate([r["text"] for r in allr]),
           "demo_leak_rate": demo_leak, "leak_gate_pass": demo_leak <= LEAK_MAX,
           "nll_bits_vs_base": nll_bits_summary(demo_nll_stats(model, tok, demos)) if demos else {}}
    if demo_leak > LEAK_MAX or not demos:
        return {**rec, "killed": True, "kill_reason": "leak_gt_5pct" if demo_leak > LEAK_MAX else "no_demos"}
    # Student-vs-base starts at kl=0 (zero-init LoRA B), so enforce absolute KL cap rather than step-0 ratio kill
    mon = T.JoltKlDriftMonitor(max_abs_kl_nats=2.0, max_drift_ratio=1e9, consecutive_rise_kill=999, warmup_steps=2, fail_closed=False)

    def mid(pm, step):
        r = midpoint_check(pm, tok, ds, base_eval, "prl_N/2", step)
        return r
    pm, tr = train_student(model, tok, demos, True, seed, wall, monitor=mon, mid_cb=mid)
    rec["train"] = tr
    if tr["killed"]:
        pm.unload()
        return {**rec, "killed": True, "kill_reason": "kl_drift"}
    if futility_abort and tr["midpoint"] and tr["midpoint"][0]["futility_flag"]:
        pm.unload()
        return {**rec, "killed": True, "kill_reason": "futility_N/2"}
    rec["adapter"] = save_adapter(pm, out_dir, "arm_prl_lora")
    rec["eval"] = full_eval(pm, tok, ds, base_cache)
    pm.unload()
    rec.update(killed=False, elapsed_s=time.monotonic() - t0)
    return rec


# ------------------------------------------------------------------ GPU: arm B (JOLT+)
def run_arm_jolt_plus(model, tok, ds, base_cache, base_eval, out_dir, seed, wall, futility_abort=False):
    import torch
    t0, T = time.monotonic(), _T()
    train, G = ds["train_tasks"], 4
    pm = attach_lora(model, STUDENT_LORA[0], STUDENT_LORA[1], seed)
    opt = make_opt(pm)
    mon = T.JoltKlDriftMonitor(max_abs_kl_nats=2.0, max_drift_ratio=2.5, consecutive_rise_kill=4, warmup_steps=3, fail_closed=False)
    n_steps = math.ceil(len(train) / B_PROBLEMS)
    mids, log, n_roll, killed = [], [], 0, False
    for step in range(n_steps):
        wall.check(f"jolt_step_{step}")
        probs = train[step * B_PROBLEMS:(step + 1) * B_PROBLEMS]
        tg = generate(pm, tok, [teacher_prompt(t) for t in probs], n=G, sample=True)
        sg = generate(pm, tok, [student_prompt(t) for t in probs], n=G, sample=True)
        rt = score_texts([(a, t) for t, g in zip(probs, tg) for a, _ in g])
        rs = score_texts([(a, t) for t, g in zip(probs, sg) for a, _ in g])
        n_roll += len(rt) + len(rs)
        pm.train()
        kl_s, kl_t, ret = [], [], []
        for pi, t in enumerate(probs):
            ctx_t, ctx_s = chat_text(tok, teacher_prompt(t)), chat_text(tok, student_prompt(t))
            aT = group_centered_advantage([1.0 if rt[pi * G + j]["passed"] else 0.0 for j in range(G)])
            aS = group_centered_advantage([1.0 if rs[pi * G + j]["passed"] else 0.0 for j in range(G)])
            ret.append(sum(1 for j in range(G) if rs[pi * G + j]["passed"]) / G)
            denom = max(1, 2 * G * len(probs))
            for j in range(G):
                a, f = tg[pi][j]
                txt = answer_text(a, f)
                cur = score_sequence_logprobs(pm, tok, ctx_t, txt, SCORE_MAX_LEN, with_grad=True)       # teacher_lp (cur == old)
                if cur["n"] == 0:
                    continue
                s_on_t = score_sequence_logprobs(pm, tok, ctx_s, txt, SCORE_MAX_LEN)["logp"]            # stop-grad
                adv = jolt_teacher_token_advantages(aT[j], s_on_t, cur["logp"].detach().tolist())
                n = min(len(adv), cur["n"])
                if n > 0:
                    loss_t = -(torch.tensor(adv[:n], device=cur["logp"].device, dtype=cur["logp"].dtype) * cur["logp"][:n]).mean() / denom
                    loss_t.backward()
                del cur
            s_old_all, t_on_s_all = [], []
            for j in range(G):
                a, f = sg[pi][j]
                txt = answer_text(a, f)
                cur = score_sequence_logprobs(pm, tok, ctx_s, txt, SCORE_MAX_LEN, with_grad=True)        # student_lp (cur == old)
                if cur["n"] == 0:
                    continue
                t_on_s = score_sequence_logprobs(pm, tok, ctx_t, txt, SCORE_MAX_LEN)["logp"]            # stop-grad
                s_old = cur["logp"].detach().tolist()
                adv = jolt_student_token_advantages(aS[j], t_on_s, s_old)
                n = min(len(adv), cur["n"])
                if n > 0:
                    loss_s = -(torch.tensor(adv[:n], device=cur["logp"].device, dtype=cur["logp"].dtype) * cur["logp"][:n]).mean() / denom
                    loss_s.backward()
                    s_old_all.append(s_old[:n])
                    t_on_s_all.append(t_on_s[:n])
                del cur
            kl_s.extend(s_old_all)
            kl_t.extend(t_on_s_all)
            torch.cuda.empty_cache()
        opt_step(pm, opt, step, n_steps)
        step_kl = jolt_step_kl(kl_s, kl_t)
        mon.record_step(step, step_kl)
        print(f"[arm_jolt_plus] step={step + 1}/{n_steps} kl={step_kl:.4f} s_pass={sum(ret) / len(ret):.3f}", flush=True)
        log.append({"step": step, "kl_nats": step_kl, "student_pass_rate": sum(ret) / len(ret), "rollouts": len(rt) + len(rs)})
        if mon.killed:
            killed = True
            break
        if step + 1 == n_steps // 2 or (n_steps == 1):  # N/2 futility look (step 12 of 25)
            pm.eval()
            mids.append(midpoint_check(pm, tok, ds, base_eval, "jolt_plus_N/2", step + 1))
    rec = {"arm": "jolt_plus", "rollouts": n_roll, "steps": len(log), "log": log, "midpoint": mids,
           "kl_drift": mon.summary(), "beta_T": BETA_T, "beta_S": BETA_S, "demo_leak_rate": None}
    if killed or (futility_abort and mids and mids[0]["futility_flag"]):
        pm.unload()
        return {**rec, "killed": True, "kill_reason": "kl_drift" if killed else "futility_N/2"}
    pm.eval()
    rec["adapter"] = save_adapter(pm, out_dir, "arm_jolt_plus_lora")
    rec["eval"] = full_eval(pm, tok, ds, base_cache)
    pm.unload()
    rec.update(killed=False, elapsed_s=time.monotonic() - t0)
    return rec


# ------------------------------------------------------------------ phases
def phase0(args, model, tok, wall, data):
    out = Path(args.out_dir)
    state = read_json(out / PHASE0) or {}
    state.pop("done", None)
    sb = _sandbox()

    def gen_fn(tasks):
        g = generate(model, tok, [student_prompt(t) for t in tasks], n=N_SAMPLES_SCREEN, sample=True)
        return [[a for a, _ in x] for x in g]

    def eval_fn(pairs):
        return sb.evaluate_batch(pairs, max_workers=8, timeout=4.0)

    screen_candidates(data["candidates"], gen_fn, eval_fn,
                      lambda t, fb: sb.format_privileged_hint(t, fb, sibling_pass=t.get("sibling_pass")),
                      state, args.target_all_fail,
                      save_fn=lambda s: write_json(out / PHASE0, {**s, "done": False}), wall=wall)
    ds = build_dataset(state, data, args.n_train, args.seed)
    return {**ds, "all_fail_tasks": None, "screened_ids": state["screened_ids"], "n_all_fail": len(state["all_fail_tasks"])}


def phase1_smoke(model, tok, ds):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    rows = [{"prompt": student_prompt(t), "answer": t.get("canonical_solution") or t.get("solution") or t["privileged_context"]}
            for t in ds["train_tasks"][:20]]
    with sdpa_kernel(SDPBackend.MATH):
        r = _T().run_20step_resume_smoke(model, tok, rows, arm="prl", lora_r=32, lr=2e-5)
    # Restore fast generation settings cleared by distill_dwc_cdopd_trainer._attach_lora
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    torch.cuda.empty_cache()
    r = {k: v for k, v in r.items() if k not in ("kl_drift_history",)}
    if not r.get("ok") or r.get("reload_weight_diff") != 0.0 or not r.get("max_weight_diff", 1) < 5e-3:
        write_json(Path("phase1_smoke_FAILED.json"), r)
        raise PilotGateError(f"Phase-1 resume smoke FAILED (fail closed): {r}")
    return r


def phase_base_eval(model, tok, ds, out_dir):
    cache_path = Path(out_dir) / "base_general_logits.pt"
    import torch
    base_cache = torch.load(cache_path, weights_only=False) if cache_path.exists() else None
    if base_cache is None:
        base_cache = build_base_general_cache(model, tok, ds["general_prompts"])
        torch.save(base_cache, cache_path)
    h1, _ = eval_pass(model, tok, ds["holdout_tasks"], 0)
    h4, _ = eval_pass(model, tok, ds["holdout_tasks"], 4)
    e1, _ = eval_pass(model, tok, ds["easy_tasks"], 0)
    return {"holdout_pass1": h1, "holdout_pass4": h4, "easy_pass1": e1, "n_general_cached": len(base_cache),
            "cache_path": str(cache_path)}, base_cache


def phase3(out_dir, ds, base_eval):
    ids_h = sorted(task_id(t) for t in ds["holdout_tasks"])
    ids_e = sorted(task_id(t) for t in ds["easy_tasks"])
    arms, metrics, evals = {}, {}, {}
    for name in ARM_ORDER:
        rec = read_json(Path(out_dir) / ARM_FILES[name]) or {}
        arms[name] = rec
        if rec.get("killed") or "eval" not in rec:
            metrics[name] = {"killed": True}
            continue
        evals[name] = rec["eval"]
        st = arm_vs_base_stats(base_eval, rec["eval"], ids_h, ids_e)
        metrics[name] = {"killed": False, "stats": st, "kld_mean_nats": rec["eval"]["kld_mean_nats"],
                         "holdout_leak_rate": rec["eval"]["holdout_leak_rate"]}
        metrics[name]["g1a"] = evaluate_g1a_guard(
            self_teacher=True, all_train_base_fail=True, demo_leak_rate=rec.get("demo_leak_rate"),
            kl_killed=bool((rec.get("kl_drift") or (rec.get("train") or {}).get("kl_drift") or {}).get("killed")),
            kld_mean_nats=rec["eval"]["kld_mean_nats"], easy_delta_pp=st["easy_pass1"]["delta_pp"])
    pair = {f"{a}_vs_{b}": pairwise_stats(evals[a], evals[b], ids_h, ids_e)
            for a, b in (("prl", "jolt_plus"), ("prl", "sft_priv"), ("jolt_plus", "sft_priv")) if a in evals and b in evals}
    ver = evaluate_pilot_verdict({k: v for k, v in metrics.items() if not v.get("killed")}) if any(not v.get("killed") for v in metrics.values()) else {"verdict": "DROP", "best_arm": None, "per_arm": {}}
    for k, v in metrics.items():
        if v.get("killed"):
            ver["per_arm"][k] = {"verdict": "DROP", "reasons": ["arm_killed"]}
    return {"arms": {k: {kk: vv for kk, vv in v.items()} for k, v in metrics.items()}, "pairwise": pair, "verdict": ver}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="prl_pilot_candidates.json")
    ap.add_argument("--out-dir", default="/content/prl_pilot_out")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--target-all-fail", type=int, default=240)
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--max-wall-hours", type=float, default=6.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--futility-abort", action="store_true", help="abort arm if N/2 holdout pass@1 <= base (default: log only)")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wall = WallClock(args.max_wall_hours)
    data = json.loads(Path(args.candidates).read_text())
    random.seed(args.seed)
    status = "COMPLETE"
    try:
        import torch
        torch.manual_seed(args.seed)
        model, tok = load_model(args.model)
        ds, _ = run_phase_if_needed(out, PHASE0, lambda: phase0(args, model, tok, wall, data), wall, "phase0")
        run_phase_if_needed(out, PHASE1, lambda: phase1_smoke(model, tok, ds), wall, "phase1_smoke")
        holder = {}

        def _be():
            r, c = phase_base_eval(model, tok, ds, out)
            holder["cache"] = c
            return r
        base_eval, _ = run_phase_if_needed(out, BASE_EVAL, _be, wall, "base_eval")
        if "cache" not in holder:
            holder["cache"] = torch.load(base_eval["cache_path"], weights_only=False)
        runners = {"sft_priv": run_arm_sft_priv, "prl": lambda *a: run_arm_prl(*a, futility_abort=args.futility_abort),
                   "jolt_plus": lambda *a: run_arm_jolt_plus(*a, futility_abort=args.futility_abort)}
        for name in ARM_ORDER:
            run_phase_if_needed(out, ARM_FILES[name], lambda n=name: runners[n](model, tok, ds, holder["cache"], base_eval, out, args.seed, wall), wall, f"arm_{name}")
            torch.cuda.empty_cache()
    except WallClockExceeded as e:
        status = f"WALL_GUARD_HALT: {e}"
    except PilotGateError as e:
        status = f"GATE_FAIL: {e}"
    receipt = {"status": status, "elapsed_h": wall.elapsed_h(), "seed": args.seed, "model": args.model, "done": status == "COMPLETE"}
    ds0, be = load_done(out, PHASE0), load_done(out, BASE_EVAL)
    if ds0 and be and all(load_done(out, f) for f in ARM_FILES.values()):
        receipt.update(phase3(out, ds0, be))
    write_json(out / RECEIPT, receipt)
    print(json.dumps({"status": status, "verdict": (receipt.get("verdict") or {}).get("verdict")}))
    return 0 if status == "COMPLETE" else 3


if __name__ == "__main__":
    sys.exit(main())
