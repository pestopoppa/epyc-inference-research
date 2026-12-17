#!/usr/bin/env python3
"""SPEC-RETREE-AND-OCYROE-PROBE-1: offline ReTree sibling-recovery eval + Ocyroe LSE microprobe.

Pure-python, deterministic toy replay. Not a target-equivalence claim: recovery
deliberately alters output; only exact_ak_dtree / guidance_only are exact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

VOCAB = 12
STOP_TOKENS = frozenset({0})
SYNTAX_TOKENS = frozenset({1, 2})  # closers, e.g. '}' ']'
ARMS = ("exact_ak_dtree", "guidance_only", "recovery_only", "combined")
STATE_MOD = (1 << 61) - 1


def _rng(*key) -> random.Random:
    h = hashlib.sha256(repr(key).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def target_probs(path: tuple) -> list[float]:
    """Deterministic toy target distribution conditioned on last 2 tokens + length parity."""
    r = _rng("T", path[-2:], len(path) % 3)
    logits = [r.gauss(0, 1.6) for _ in range(VOCAB)]
    logits[0] -= 2.5  # stop is rare
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    s = sum(e)
    return [x / s for x in e]


def draft_scores(path: tuple) -> list[float]:
    """Noisy draft: target probs perturbed (imperfect, so rejections happen)."""
    p = target_probs(path)
    r = _rng("D", path[-2:], len(path) % 3)
    return [x * math.exp(r.gauss(0, 0.9)) for x in p]


def argmax(xs):
    return max(range(len(xs)), key=lambda i: (xs[i], -i))


def gdn_step(state: int, tok: int) -> int:
    """Toy GDN recurrent state update (non-commutative, order sensitive)."""
    return (state * 0x5851F42D4C957F2D + tok * 0x9E3779B1 + 0x14057B7EF767814F) % STATE_MOD


class PairHistory:
    """Config-keyed token-pair frequency history. Frozen => observe() is a no-op."""

    def __init__(self, config_key: str, frozen: bool = True):
        self.config_key = config_key
        self.frozen = frozen
        self._counts: dict[tuple, int] = {}

    def observe(self, prev: int, tok: int) -> None:
        if not self.frozen:
            self._counts[(prev, tok)] = self._counts.get((prev, tok), 0) + 1

    def snapshot(self) -> dict:
        return dict(self._counts)  # copy => later updates cannot leak into it

    def load(self, counts: dict) -> None:
        self._counts = dict(counts)


def build_history(config_key: str, n_seq: int = 40, length: int = 40) -> PairHistory:
    """Calibrate on separate seeds (disjoint from eval prompts), then freeze."""
    h = PairHistory(config_key, frozen=False)
    for i in range(n_seq):
        path = (3 + i % 5,)
        for _ in range(length):
            nxt = argmax(target_probs(path))
            h.observe(path[-1], nxt)
            path += (nxt,)
    h.frozen = True
    return h


@dataclass
class Node:
    idx: int
    parent: int
    tok: int
    path: tuple
    children: dict = field(default_factory=dict)
    tprobs: list = field(default_factory=list)  # target dist AFTER this node's path
    state: int = 0  # GDN snapshot after consuming this node's token


def build_tree(ctx: tuple, ctx_state: int, budget: int, guide_snap: dict | None) -> list[Node]:
    """Best-first tree with exactly `budget` nodes (+root). guide_snap reweights draft scores."""
    root = Node(0, -1, -1, ctx, state=ctx_state)
    nodes = [root]
    frontier = [(0, 1.0)]
    while len(nodes) < budget + 1 and frontier:
        frontier.sort(key=lambda x: (-x[1], x[0]))
        pi, sc = frontier.pop(0)
        par = nodes[pi]
        ds = draft_scores(par.path)
        cand = sorted(range(VOCAB), key=lambda t: (-ds[t], t))
        cand = [t for t in cand if t not in par.children and t not in STOP_TOKENS]
        if not cand:
            continue

        def w(t):
            s = ds[t]
            if guide_snap is not None:
                s *= 1.0 + 0.5 * math.log1p(guide_snap.get((par.path[-1], t), 0))
            return s

        t = max(cand, key=lambda x: (w(x), -x))
        child = Node(len(nodes), pi, t, par.path + (t,), state=gdn_step(par.state, t))
        par.children[t] = child.idx
        nodes.append(child)
        frontier.append((child.idx, sc * w(t)))
        frontier.append((pi, sc * 0.7))  # keep expanding siblings
    for n in nodes:
        n.tprobs = target_probs(n.path)
    return nodes


@dataclass
class Cfg:
    recovery: bool = False
    guidance: bool = False
    prob_floor: float = 0.12
    min_freq: int = 2
    max_recovery_per_round: int = 1


def verify_round(nodes: list[Node], cfg: Cfg, hist_snap: dict, root_state: int):
    """Walk the scored tree. Returns (committed tokens, final state, info)."""
    cur = 0
    committed: list[int] = []
    state = root_state
    recoveries = 0
    blocked = {"stop": 0, "syntax": 0, "floor": 0, "freq": 0}
    events = []
    while True:
        n = nodes[cur]
        a = argmax(n.tprobs)
        if a in n.children:
            cur = n.children[a]
            committed.append(a)
            state = nodes[cur].state
            continue
        # rejection point
        cand_tok = None
        if cfg.recovery and recoveries < cfg.max_recovery_per_round and n.children:
            ranked = sorted(n.children, key=lambda t: (-n.tprobs[t], t))
            for t in ranked:
                if a in STOP_TOKENS or t in STOP_TOKENS:
                    blocked["stop"] += 1
                    continue
                if a in SYNTAX_TOKENS or t in SYNTAX_TOKENS:
                    blocked["syntax"] += 1
                    continue
                if n.tprobs[t] < cfg.prob_floor:
                    blocked["floor"] += 1
                    continue
                prev = n.path[-1] if n.path else -1
                if hist_snap.get((prev, t), 0) < cfg.min_freq:
                    blocked["freq"] += 1
                    continue
                cand_tok = t
                break
        if cand_tok is not None:
            recoveries += 1
            events.append({"argmax": a, "recovered": cand_tok,
                           "p_argmax": n.tprobs[a], "p_recovered": n.tprobs[cand_tok]})
            cur = n.children[cand_tok]
            committed.append(cand_tok)
            state = nodes[cur].state
            continue
        # bonus token from target at final node
        committed.append(a)
        state = gdn_step(state, a)
        return committed, state, {"recoveries": recoveries, "events": events,
                                  "blocked": blocked, "accepted_nodes": len(committed) - 1}


def generate(arm: str, prompt: tuple, history: PairHistory, budget: int, length: int,
             max_rec: int = 1, recovery_override: bool | None = None):
    cfg = Cfg(recovery=arm in ("recovery_only", "combined"),
              guidance=arm in ("guidance_only", "combined"),
              max_recovery_per_round=max_rec)
    if recovery_override is not None:
        cfg.recovery = recovery_override
    ctx = prompt
    state = 0
    for t in ctx:
        state = gdn_step(state, t)
    out: list[int] = []
    rounds = []
    node_counts = []
    parity_ok = True
    while len(out) < length:
        snap = history.snapshot()  # PRE-update snapshot for this round
        nodes = build_tree(ctx, state, budget, snap if cfg.guidance else None)
        node_counts.append(len(nodes) - 1)
        toks, state, info = verify_round(nodes, cfg, snap, state)
        # rollback parity: committed state must equal sequential replay (rejected branches leave no trace)
        ref = 0
        for t in ctx + tuple(toks):
            ref = gdn_step(ref, t)
        if ref != state:
            parity_ok = False
        prev = ctx[-1]
        for t in toks:  # update only after the round's decisions are made
            history.observe(prev, t)
            prev = t
        out.extend(toks)
        ctx = ctx + tuple(toks)
        rounds.append(info)
    return {"out": out[:length], "rounds": rounds, "node_counts": node_counts, "gdn_parity": parity_ok}


def evaluate_arms(n_prompts: int = 24, budget: int = 12, length: int = 48, config_key: str = "toy-v1") -> dict:
    hist = build_history(config_key)
    frozen_counts = hist.snapshot()
    res = {a: {"tokens": 0, "rounds": 0, "recoveries": 0, "mismatch": 0, "compared": 0,
               "tv_sum": 0.0, "rec_events": 0, "gdn_parity": True, "node_counts": set(),
               "blocked": {"stop": 0, "syntax": 0, "floor": 0, "freq": 0}} for a in ARMS}
    exact_outs = {}
    for i in range(n_prompts):
        prompt = (7 + i % 4, 5 + i % 3, 4 + i % 6)
        for arm in ARMS:
            h = PairHistory(config_key, frozen=True)
            h.load(frozen_counts)
            g = generate(arm, prompt, h, budget, length)
            r = res[arm]
            r["tokens"] += len(g["out"])
            r["rounds"] += len(g["rounds"])
            r["gdn_parity"] &= g["gdn_parity"]
            r["node_counts"].update(g["node_counts"])
            for rd in g["rounds"]:
                r["recoveries"] += rd["recoveries"]
                for k, v in rd["blocked"].items():
                    r["blocked"][k] += v
                for e in rd["events"]:
                    r["rec_events"] += 1
                    r["tv_sum"] += 1.0  # greedy target: point-mass shift => TV=1
            if arm == "exact_ak_dtree":
                exact_outs[i] = g["out"]
            ex = exact_outs[i]
            r["compared"] += len(ex)
            r["mismatch"] += sum(1 for x, y in zip(ex, g["out"]) if x != y)
    arms_out = {}
    for a in ARMS:
        r = res[a]
        exact = r["mismatch"] == 0
        arms_out[a] = {
            "committed_per_round": round(r["tokens"] / r["rounds"], 4),
            "rounds": r["rounds"],
            "recoveries": r["recoveries"],
            "recoveries_per_round": round(r["recoveries"] / r["rounds"], 4),
            "nodes_per_round_set": sorted(r["node_counts"]),
            "token_mismatch_vs_exact": round(r["mismatch"] / r["compared"], 4),
            "output_identical_to_exact": exact,
            "target_equivalent": bool(exact and r["recoveries"] == 0),
            "target_divergence_events": r["rec_events"],
            "greedy_event_tv_vs_target": 1.0 if r["rec_events"] else 0.0,
            "gdn_rollback_parity": r["gdn_parity"],
            "blocked": r["blocked"],
        }
    return {"config_key": config_key, "budget_nodes": budget, "n_prompts": n_prompts,
            "length": length, "history_frozen": True,
            "history_pairs": len(frozen_counts), "arms": arms_out}


# ---------------- Ocyroe LSE microprobe ----------------

def _vec(r, d):
    return [r.gauss(0, 1) for _ in range(d)]


def _lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _attend(q, keys, vals, scale):
    sc = [scale * sum(a * b for a, b in zip(q, k)) for k in keys]
    lse = _lse(sc)
    d = len(vals[0])
    out = [0.0] * d
    for s, v in zip(sc, vals):
        w = math.exp(s - lse)
        for j in range(d):
            out[j] += w * v[j]
    return out, lse


def tree_parents(kind: str, n: int) -> list[int]:
    if kind == "chain":
        return [i - 1 for i in range(n)]
    if kind == "binary":
        return [(i - 1) // 2 for i in range(n)]
    if kind == "wide":
        return [-1] + [0] * (n - 1)
    if kind == "forest":
        return [-1 if i % 4 == 0 else i - 1 for i in range(n)]
    if kind == "skewed":
        return [-1] + [max(0, i - 1 - (i % 3 == 0) * 2) for i in range(1, n)]
    raise ValueError(kind)


def ancestors(parents, i):
    out = [i]
    while parents[i] >= 0:
        i = parents[i]
        out.append(i)
    return sorted(out)


def ocyroe_case(kind: str, n_nodes: int, prefix_len: int, d: int = 8, seed: int = 0) -> dict:
    r = _rng("ocy", kind, n_nodes, prefix_len, seed)
    parents = tree_parents(kind, n_nodes)
    scale = 1.0 / math.sqrt(d)
    pk = [_vec(r, d) for _ in range(prefix_len)]
    pv = [_vec(r, d) for _ in range(prefix_len)]
    tk = [_vec(r, d) for _ in range(n_nodes)]
    tv = [_vec(r, d) for _ in range(n_nodes)]
    qs = [_vec(r, d) for _ in range(n_nodes)]
    max_abs = max_rel = 0.0
    for i in range(n_nodes):
        anc = ancestors(parents, i)
        # exact reference: one softmax over prefix + tree-masked suffix
        ref, _ = _attend(qs[i], pk + [tk[j] for j in anc], pv + [tv[j] for j in anc], scale)
        # decomposition: separate prefix and masked-suffix passes, LSE merge
        op, lp = _attend(qs[i], pk, pv, scale)
        ot, lt = _attend(qs[i], [tk[j] for j in anc], [tv[j] for j in anc], scale)
        m = max(lp, lt)
        wp, wt = math.exp(lp - m), math.exp(lt - m)
        got = [(wp * a + wt * b) / (wp + wt) for a, b in zip(op, ot)]
        for x, y in zip(ref, got):
            e = abs(x - y)
            max_abs = max(max_abs, e)
            max_rel = max(max_rel, e / max(abs(x), 1e-12))
    return {"topology": kind, "nodes": n_nodes, "prefix_len": prefix_len, "head_dim": d,
            "max_abs_err": max_abs, "max_rel_err": max_rel}


def ocyroe_probe() -> dict:
    cases = [ocyroe_case(k, n, p) for k in ("chain", "binary", "wide", "forest", "skewed")
             for n in (7, 16, 31) for p in (1, 17, 128)]
    worst_abs = max(c["max_abs_err"] for c in cases)
    worst_rel = max(c["max_rel_err"] for c in cases)
    for c in cases:
        c["max_abs_err"] = float(f"{c['max_abs_err']:.3e}")
        c["max_rel_err"] = float(f"{c['max_rel_err']:.3e}")
    return {
        "n_cases": len(cases),
        "worst_max_abs_err": float(f"{worst_abs:.3e}"),
        "worst_max_rel_err": float(f"{worst_rel:.3e}"),
        "parity_pass_abs_1e-12": worst_abs < 1e-12,
        "dtype": "python float64",
        "cases": cases,
        "provenance": {
            "intake_id": "intake-4186",
            "arxiv_id": "2612.26162v1",
            "anchored_html_substantive": False,
            "anchored_html_note": "1659-char titleless HTML boilerplate with arXiv id + conversion error; no abstract/claims",
            "pdf_text_truncated_at_chars": 60000,
            "pdf_truncation_note": "ends mid-Table 9, page 14 of declared 15",
            "algorithm_source": "PDF sections 3.2-3.3 (PDF-supported, not machine-anchored)",
            "merge_formula": "(exp(lP-m)*OP + exp(lT-m)*OT)/(exp(lP-m)+exp(lT-m)), m=max(lP,lT)",
            "pdf_speedups_used": False,
            "speedup_claims_recorded": None,
            "measures_wallclock": False,
            "status": "experimental-equivalence-microprobe; provenance repair pending",
            "reference": "exact full-tree attention (single softmax over prefix + ancestor-masked suffix)",
        },
    }


def build_receipt() -> dict:
    return {
        "spec": "SPEC-RETREE-AND-OCYROE-PROBE-1",
        "deterministic": True,
        "source_intake": {"retree": ["intake-4187", "intake-4239"], "ocyroe": ["intake-4186"]},
        "scope_note": ("Toy offline replay: synthetic hash-seeded target/draft, pure python. "
                       "No real-model, wall-clock or speedup claims. Target equivalence is NOT claimed "
                       "for any arm in which recovery fires."),
        "retree": evaluate_arms(),
        "ocyroe_lse": ocyroe_probe(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-receipt", type=Path, default=None)
    a = ap.parse_args(argv)
    rec = build_receipt()
    txt = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    if a.write_receipt:
        a.write_receipt.parent.mkdir(parents=True, exist_ok=True)
        a.write_receipt.write_text(txt)
    for k, v in rec["retree"]["arms"].items():
        print(k, v["committed_per_round"], "rec/rd", v["recoveries_per_round"],
              "mismatch", v["token_mismatch_vs_exact"], "equiv", v["target_equivalent"])
    o = rec["ocyroe_lse"]
    print("ocyroe worst abs/rel", o["worst_max_abs_err"], o["worst_max_rel_err"], o["parity_pass_abs_1e-12"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
