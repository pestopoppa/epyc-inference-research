#!/usr/bin/env python3
"""DS41-VERIFY-4-COST-CONTROLLER-SPEC-1 (P5): offline, exact-routing-only speculative-depth controller replay.

Inputs: the RT-10 DS41-Flash routing-trace manifest (data/c26-campaign-20261130/RT10-DS41F-TRACE-MANIFEST.json) and the
retained epyc.moe.routing_trace.v1 shard binaries it pins by sha256 (routing_trace.rows.bin / routing_trace.ids.i16).
Nothing here loads a model; it replays the EXACT captured routes (no router predictor) under a fixed cost model.

Replay model (per decode window, causal):
  * at position t a controller picks a draft depth d in 0..D_MAX and a predicted hot-expert set per layer;
  * verify batch = rows t..t+d; accepted drafts n_acc = leading run of acc==1 over rows t+1..t+d (ground truth labels);
  * tokens emitted = 1 + n_acc; cycle cost = c_base + c_expert * sum_l |union_{verify rows} experts_l| / (L*K)
    + c_draft * d + (c_sunk if d == 0)   <- explicit d=0 sunk draft latency (drafter armed, nothing verified);
  * the controller observes only the verified rows (their exact routes and acceptance outcome) before the next cycle.
Renewal rate = total tokens / total cost. The retrospective optimal-depth oracle maximises that ratio exactly over every
depth path (Dinkelbach iteration on a DP over the same cycle DAG), so every controller's regret is >= 0 by construction.
Top-k recall/F1: each controller's predicted hot set (pred_k experts per layer) vs the true union routed by the verify batch.

Controllers:
  turbospec_d0   TurboSpec + d=0: renewal-rate search over d=0..4 from EWMA acceptance and EWMA marginal route cost,
                 charging the explicit d=0 sunk draft latency. Hot set = most recent verified token's experts.
  adaspec_np     AdaSpec np>1: adaptive multi-candidate / multi-depth threshold. Extends depth while the np-candidate
                 survival estimate 1-(1-a^d)^np clears an adaptive threshold tau (raised on early rejection, lowered on
                 full acceptance). Hot set = frequency over the last np verified tokens.
  r0_ewma_stmoe  R0 EWMA / ST-MoE: per-layer EWMA of per-expert activation (hot set = top pred_k) and EWMA route cost
                 per verify width; depth = argmax expected tokens / expected cost.
  fate_r4_floor  Fate zero-training R4 floor: no learned state; consecutive-token routing overlap (mean Jaccard of the
                 last two verified tokens) is the acceptance proxy; below the floor -> d=0, else d=round(4*overlap)
                 clipped to [1, 4] (R4). Hot set = last token's experts, then previous token's.

If the shard binaries are not found (or fail sha256), the receipt is written with status BLOCKED_* and no numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO / "data/c26-campaign-20261130/RT10-DS41F-TRACE-MANIFEST.json"
DEFAULT_OUT = REPO / "data/ds41-verify-20261204/p5_cost_controller_replay.json"
DEFAULT_SEARCH_ROOTS = (REPO / "data/ds41-verify-20261204/traces", REPO / "data/c26-campaign-20261130/rt10-traces",
                        Path("/mnt/raid0/llm/tmp"))
SCHEMA_ID = "epyc.moe.routing_trace.v1"
ROW_DTYPE = np.dtype([("sample_id", "<u4"), ("pos", "<u4"), ("step", "<u4"),
                      ("spec_block", "<u2"), ("phase", "u1"), ("acc", "u1")])
DECODE = 1
D_MAX = 4
CONTROLLERS = ("turbospec_d0", "adaspec_np", "r0_ewma_stmoe", "fate_r4_floor")


@dataclass(frozen=True)
class CostModel:
    c_base: float = 1.0     # non-expert per-forward cost (attention, dense, launch)
    c_expert: float = 1.0   # cost of a full single-token expert footprint (L*K unique experts)
    c_draft: float = 0.15   # per drafted token
    c_sunk: float = 0.10    # explicit d=0 sunk draft latency


@dataclass
class Window:
    """One decode window: exact routes [T, L, K] (-1 pad) and acceptance labels [T]."""
    ids: np.ndarray
    acc: np.ndarray
    sets: list = field(default_factory=list)  # [T][L] frozenset

    def __post_init__(self):
        if not self.sets:
            self.sets = [[frozenset(int(e) for e in self.ids[t, li] if e >= 0) for li in range(self.ids.shape[1])]
                         for t in range(self.ids.shape[0])]

    @property
    def T(self) -> int:
        return int(self.ids.shape[0])

    @property
    def L(self) -> int:
        return int(self.ids.shape[1])


# ------------------------------------------------------------------------------------------------ cost / transitions
def n_accepted(w: Window, t: int, d: int) -> int:
    n = 0
    for j in range(t + 1, t + 1 + d):
        if not w.acc[j]:
            break
        n += 1
    return n


def union_size(w: Window, t: int, d: int) -> int:
    return sum(len(frozenset().union(*(w.sets[j][li] for j in range(t, t + d + 1)))) for li in range(w.L))


def cycle(w: Window, t: int, d: int, cm: CostModel, k_norm: int):
    """(tokens, cost, next_t) for depth d at position t (d clipped to the window tail)."""
    d = min(d, w.T - 1 - t)
    a = n_accepted(w, t, d)
    cost = cm.c_base + cm.c_expert * union_size(w, t, d) / k_norm + cm.c_draft * d + (cm.c_sunk if d == 0 else 0.0)
    return 1 + a, cost, t + 1 + a, d


def oracle_rate(windows, cm: CostModel, k_norm: int, iters: int = 60):
    """Exact max over depth paths of sum(tokens)/sum(cost) (Dinkelbach on a per-window DP)."""
    edges = []
    for w in windows:
        e = [[cycle(w, t, d, cm, k_norm) for d in range(min(D_MAX, w.T - 1 - t) + 1)] for t in range(w.T)]
        edges.append((w.T, e))
    lam = 0.0
    for _ in range(iters):
        tok = cost = 0.0
        for T, e in edges:
            best = [0.0] * (T + 1)
            arg = [None] * (T + 1)
            for t in range(T - 1, -1, -1):
                cand = [(tk - lam * c + best[nt], i) for i, (tk, c, nt, _d) in enumerate(e[t])]
                best[t], arg[t] = max(cand)
            t = 0
            while t < T:
                tk, c, nt, _d = e[t][arg[t]]
                tok, cost, t = tok + tk, cost + c, nt
        new = tok / cost
        if abs(new - lam) < 1e-13:
            break
        lam = new
    return lam


# ------------------------------------------------------------------------------------------------ controllers
def _topk_from_counts(counts: dict, k: int) -> frozenset:
    return frozenset(e for e, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k])


class Controller:
    name = "base"

    def __init__(self, L: int, k_norm: int, cm: CostModel, pred_k: int):
        self.L, self.k_norm, self.cm, self.pred_k = L, k_norm, cm, pred_k
        self.alpha = 0.5                      # EWMA acceptance estimate (shared prior)
        self.hist = []                        # verified per-token route sets (most recent last)

    def reset_window(self):
        self.hist = []

    def observe(self, w: Window, t: int, d: int, n_acc: int):
        if d > 0:
            # per-draft acceptance: accepted ones + the first rejection (if any) are Bernoulli observations
            obs = [1] * n_acc + ([0] if n_acc < d else [])
            for o in obs:
                self.alpha = 0.8 * self.alpha + 0.2 * o
        self.hist.extend(w.sets[j] for j in range(t, t + 1 + n_acc))
        self.hist = self.hist[-8:]

    def _exp_tokens(self, d: int) -> float:
        a = min(max(self.alpha, 1e-6), 1 - 1e-6)
        return (1 - a ** (d + 1)) / (1 - a)

    def _cost(self, d: int, route: float) -> float:
        return self.cm.c_base + self.cm.c_expert * route + self.cm.c_draft * d + (self.cm.c_sunk if d == 0 else 0.0)

    def depth(self) -> int:
        raise NotImplementedError

    def hot(self) -> list:
        raise NotImplementedError


class TurboSpecD0(Controller):
    name = "turbospec_d0"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.r1, self.dr = 1.0, 0.6   # EWMA normalised route cost of 1 token and marginal per extra token

    def observe(self, w, t, d, n_acc):
        u1 = union_size(w, t, 0) / self.k_norm
        self.r1 = 0.8 * self.r1 + 0.2 * u1
        if d > 0:
            self.dr = 0.8 * self.dr + 0.2 * max(union_size(w, t, d) / self.k_norm - u1, 0.0) / d
        super().observe(w, t, d, n_acc)

    def depth(self):
        rates = [self._exp_tokens(d) / self._cost(d, self.r1 + self.dr * d) for d in range(D_MAX + 1)]
        return int(np.argmax(rates))

    def hot(self):
        return [self.hist[-1][li] if self.hist else frozenset() for li in range(self.L)]


class AdaSpecNP(Controller):
    name = "adaspec_np"

    def __init__(self, *a, n_cand: int = 2, tau0: float = 0.5, **kw):
        super().__init__(*a, **kw)
        self.np_, self.tau = n_cand, tau0

    def observe(self, w, t, d, n_acc):
        if d > 0:
            self.tau = min(0.95, self.tau + 0.05) if n_acc < d else max(0.05, self.tau - 0.05)
        super().observe(w, t, d, n_acc)

    def depth(self):
        d = 0
        while d < D_MAX and 1 - (1 - self.alpha ** (d + 1)) ** self.np_ >= self.tau:
            d += 1
        return d

    def hot(self):
        out = []
        for li in range(self.L):
            c = {}
            for s in self.hist[-self.np_:]:
                for e in s[li]:
                    c[e] = c.get(e, 0) + 1
            out.append(_topk_from_counts(c, self.pred_k))
        return out


class R0EwmaSTMoE(Controller):
    name = "r0_ewma_stmoe"

    def __init__(self, *a, beta: float = 0.3, **kw):
        super().__init__(*a, **kw)
        self.beta = beta
        self.score = [dict() for _ in range(self.L)]
        self.route = {d: 1.0 + 0.6 * d for d in range(D_MAX + 1)}   # EWMA route cost per verify width

    def observe(self, w, t, d, n_acc):
        for j in range(t, t + 1 + n_acc):
            for li in range(self.L):
                sc = self.score[li]
                for e in list(sc):
                    sc[e] *= 1 - self.beta
                for e in w.sets[j][li]:
                    sc[e] = sc.get(e, 0.0) + self.beta
        dd = min(d, w.T - 1 - t)
        self.route[dd] = 0.7 * self.route[dd] + 0.3 * union_size(w, t, dd) / self.k_norm
        super().observe(w, t, d, n_acc)

    def depth(self):
        rates = [self._exp_tokens(d) / self._cost(d, self.route[d]) for d in range(D_MAX + 1)]
        return int(np.argmax(rates))

    def hot(self):
        return [_topk_from_counts(self.score[li], self.pred_k) for li in range(self.L)]


class FateR4Floor(Controller):
    name = "fate_r4_floor"

    def __init__(self, *a, floor: float = 0.2, **kw):
        super().__init__(*a, **kw)
        self.floor = floor

    def overlap(self) -> float:
        if len(self.hist) < 2:
            return 0.0
        a, b = self.hist[-1], self.hist[-2]
        js = [len(a[li] & b[li]) / len(a[li] | b[li]) for li in range(self.L) if a[li] | b[li]]
        return float(np.mean(js)) if js else 0.0

    def depth(self):
        ov = self.overlap()
        return 0 if ov < self.floor else int(min(D_MAX, max(1, round(D_MAX * ov))))

    def hot(self):
        out = []
        for li in range(self.L):
            last = sorted(self.hist[-1][li]) if self.hist else []
            prev = sorted(self.hist[-2][li] - self.hist[-1][li]) if len(self.hist) > 1 else []
            out.append(frozenset((last + prev)[: self.pred_k]))
        return out


CLASSES = {c.name: c for c in (TurboSpecD0, AdaSpecNP, R0EwmaSTMoE, FateR4Floor)}


# ------------------------------------------------------------------------------------------------ replay
def prf(tp: int, n_pred: int, n_true: int):
    recall = tp / n_true if n_true else 0.0
    precision = tp / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return recall, precision, f1


def replay(windows, name: str, cm: CostModel, k_norm: int, pred_k: int, oracle: float | None = None) -> dict:
    L = windows[0].L
    ctl = CLASSES[name](L, k_norm, cm, pred_k)
    tok = cost = 0.0
    tp = n_pred = n_true = 0
    depths = [0] * (D_MAX + 1)
    for w in windows:
        ctl.reset_window()
        t = 0
        while t < w.T:
            d_req = ctl.depth()
            hot = ctl.hot()
            tk, c, nt, d = cycle(w, t, d_req, cm, k_norm)
            for li in range(L):
                true = frozenset().union(*(w.sets[j][li] for j in range(t, t + d + 1)))
                tp += len(hot[li] & true)
                n_pred += len(hot[li])
                n_true += len(true)
            ctl.observe(w, t, d, tk - 1)
            depths[d] += 1
            tok, cost, t = tok + tk, cost + c, nt
    r, p, f1 = prf(tp, n_pred, n_true)
    rate = tok / cost
    out = {"renewal_rate": rate, "tokens": int(tok), "cost": cost, "cycles": sum(depths),
           "depth_histogram": {str(d): n for d, n in enumerate(depths)},
           "topk_recall": r, "topk_precision": p, "topk_f1": f1}
    if oracle is not None:
        out["renewal_regret"] = oracle - rate
        out["renewal_regret_rel"] = (oracle - rate) / oracle
    return out


def run_all(windows, cm: CostModel = CostModel(), k: int = 6, pred_k: int = 12) -> dict:
    k_norm = windows[0].L * k
    orc = oracle_rate(windows, cm, k_norm)
    return {"oracle_renewal_rate": orc,
            "controllers": {n: replay(windows, n, cm, k_norm, pred_k, orc) for n in CONTROLLERS}}


# ------------------------------------------------------------------------------------------------ IO
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load_windows(shard_dir: Path, manifest: dict) -> list:
    rows = np.fromfile(shard_dir / "routing_trace.rows.bin", dtype=ROW_DTYPE)
    nl, mk = len(manifest["layers"]), max(x["top_k"] for x in manifest["layers"])
    ids = np.fromfile(shard_dir / "routing_trace.ids.i16", dtype="<i2").reshape(rows.size, nl, mk)
    out = []
    dec = rows["phase"] == DECODE
    for sid in sorted(set(rows["sample_id"][dec].tolist())):
        m = dec & (rows["sample_id"] == sid)
        idx = np.nonzero(m)[0]
        idx = idx[np.argsort(rows["pos"][idx], kind="stable")]
        if idx.size >= 2:
            out.append(Window(ids[idx], rows["acc"][idx].astype(bool)))
    return out


def find_shards(manifest_entry: dict, roots) -> Path | None:
    want = manifest_entry["ids"]["sha256"]
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dp, dns, fns in os.walk(root):
            if len(Path(dp).parts) - base >= 5:
                dns[:] = []
            if "routing_trace.json" in fns and "routing_trace.ids.i16" in fns:
                try:
                    m = json.loads((Path(dp) / "routing_trace.json").read_text())
                except (OSError, ValueError):
                    continue
                if m.get("ids", {}).get("sha256") == want:
                    return Path(dp)
    return None


def canonical_sha(doc: dict) -> str:
    s = json.dumps({k: v for k, v in doc.items() if k != "content_sha256"}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--trace-dir", action="append", default=[], help="domain=DIR (overrides search)")
    ap.add_argument("--search-root", action="append", type=Path, default=None)
    ap.add_argument("--pred-k", type=int, default=12)
    a = ap.parse_args(argv)

    man = json.loads(a.manifest.read_text())
    cm = CostModel()
    explicit = dict(x.split("=", 1) for x in a.trace_dir)
    roots = a.search_root or list(DEFAULT_SEARCH_ROOTS)
    doc = {"task_id": "DS41-VERIFY-4-COST-CONTROLLER-SPEC-1", "phase": "P5", "date": "2026-12-04",
           "kind": "offline_exact_routing_only_controller_replay", "model": man.get("model"),
           "manifest": str(a.manifest), "manifest_sha256": sha256_file(a.manifest),
           "cost_model": cm.__dict__, "d_max": D_MAX, "pred_k": a.pred_k, "controllers": list(CONTROLLERS),
           "oracle": "retrospective optimal-depth path (Dinkelbach + DP, exact max renewal rate)", "domains": {}}
    status = "OK"
    for dom in ("prose", "code"):
        ent = man[f"{dom}_manifest"]
        rec = {"ids_sha256_expected": ent["ids"]["sha256"], "rows_sha256_expected": ent["rows_sha256"]}
        d = Path(explicit[dom]) if dom in explicit else find_shards(ent, roots)
        if d is None or not (d / "routing_trace.ids.i16").exists():
            rec["status"] = "BLOCKED_TRACE_BINARIES_NOT_RETAINED"
            rec["searched_roots"] = [str(r) for r in ([explicit[dom]] if dom in explicit else roots)]
            status = "BLOCKED_TRACE_BINARIES_NOT_RETAINED"
            doc["domains"][dom] = rec
            continue
        ids_sha, rows_sha = sha256_file(d / "routing_trace.ids.i16"), sha256_file(d / "routing_trace.rows.bin")
        rec.update(trace_dir=str(d), ids_sha256=ids_sha, rows_sha256=rows_sha)
        if ids_sha != ent["ids"]["sha256"] or rows_sha != ent["rows_sha256"]:
            rec["status"] = "BLOCKED_SHA256_MISMATCH"
            status = "BLOCKED_SHA256_MISMATCH"
            doc["domains"][dom] = rec
            continue
        wins = load_windows(d, ent)
        n_acc_rows = int(sum(w.acc.sum() for w in wins))
        rec.update(decode_windows=len(wins), decode_rows=int(sum(w.T for w in wins)), accepted_label_rows=n_acc_rows)
        if not wins or n_acc_rows == 0:
            rec["status"] = "BLOCKED_NO_ACCEPTANCE_LABELS"
            status = "BLOCKED_NO_ACCEPTANCE_LABELS" if status == "OK" else status
            doc["domains"][dom] = rec
            continue
        rec.update(run_all(wins, cm, int(ent["layers"][0]["top_k"]), a.pred_k), status="OK")
        doc["domains"][dom] = rec
    doc["status"] = status
    if status != "OK":
        doc["note"] = ("No controller numbers emitted: the RT-10 shard binaries pinned by the manifest sha256 were not "
                       "found/valid. Re-run with --trace-dir prose=DIR --trace-dir code=DIR once retained.")
    doc["content_sha256"] = canonical_sha(doc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": status, "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
