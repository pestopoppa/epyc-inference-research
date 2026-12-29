#!/usr/bin/env python3
"""DS41F-HOPT-BELADY-AND-MAYA-REPLAY-1: offline, CPU-only, no GPU, no SSD tier.

(a) Belady OPT / Perfect H-OPT (H=1..3) vs LRU/LFU/ELDR(ExactClassLRU) on real DS41F routing traces,
    plus rejected-draft expert overlap vs last-token baseline (synthetic drafts; no real draft traces archived).
(b) Maya #1068 CPU-cold vs <=512 MiB node-local pinned-GPU-hot miss-cost crossover, single-owner shard
    invariant checker, verify-window expert-union cardinality telemetry (M5 >=20% drop trigger).
(c) Basalt #5179 default-OFF fixed-denominator share/gap tail-suppression + dual demand/accepted learning stats.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TRACE_ROOT = Path("/mnt/raid0/llm/epyc-inference-research/data/ds41-verify-20261204/traces")
ROWS, LAYERS, TOPK, N_EXPERT = 1088, 40, 6, 384
PREFILL = 512
EXPERT_BYTES = 3342336
MIB = 1024 * 1024
BIG = 1 << 30
OUT = REPO / "data/c26-campaign-20261130/DS41F-HOPT-BELADY-AND-MAYA-REPLAY-1.json"
EXPERT_TOTAL_GIB = 765.6
HOST_DDR5_GB = 1130.0


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_trace(domain: str, root: Path = TRACE_ROOT) -> tuple[np.ndarray, Path]:
    p = root / domain / "shard-000000" / "routing_trace.ids.i16"
    return np.fromfile(p, dtype=np.int16).reshape(ROWS, LAYERS, TOPK).astype(np.int64), p


# ---------------------------------------------------------------- (a) policies
def next_use_table(ids: np.ndarray, n_expert: int = N_EXPERT) -> np.ndarray:
    """nxt[t, e] = first step >= t that uses e (BIG if never). Shape [T+1, n_expert]."""
    t_n = ids.shape[0]
    nxt = np.full((t_n + 1, n_expert), BIG, dtype=np.int64)
    for t in range(t_n - 1, -1, -1):
        nxt[t] = nxt[t + 1]
        nxt[t, ids[t]] = t
    return nxt


def sim_layer(ids: np.ndarray, slots: int, policy: str, horizon: int | None = None,
              count_from: int = 0) -> tuple[int, int]:
    """Replay one layer. policy in lru|lfu|opt. opt horizon None=Belady, H=Perfect H-OPT
    (next-use visible only within H future steps; beyond that ties broken LRU)."""
    nxt = next_use_table(ids) if policy == "opt" else None
    res: set[int] = set()
    last: dict[int, int] = {}
    freq: dict[int, int] = {}
    hits = acc = 0
    for t in range(ids.shape[0]):
        step = [int(e) for e in ids[t]]
        done: set[int] = set()
        for e in step:
            if e in res:
                done.add(e)
                if t >= count_from:
                    hits += 1
        for e in step:
            if t >= count_from:
                acc += 1
            if e in res and e in done:
                pass
            else:
                if len(res) >= slots:
                    cand = [r for r in res if r not in done]
                    if not cand:
                        continue  # bypass
                    victim = min(cand, key=lambda r: _key(policy, r, t, last, freq, nxt, horizon))
                    res.discard(victim)
                res.add(e)
                done.add(e)
            last[e] = t
            freq[e] = freq.get(e, 0) + 1
    return hits, acc


def _key(policy, r, t, last, freq, nxt, horizon):
    if policy == "lru":
        return (last[r],)
    if policy == "lfu":
        return (freq[r], last[r])
    d = int(nxt[t + 1, r]) - t  # distance of next use after this step
    cap = BIG if horizon is None else horizon + 1
    d = min(d, cap)
    return (-d, last[r])  # farthest next use first; ties -> LRU


def _load_class_lru():
    path = REPO / "scripts" / "benchmark" / "moe_cache_keep_eldr.py"
    spec = importlib.util.spec_from_file_location("moe_cache_keep_eldr_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.ExactClassLRU


def sim_eldr(trace: np.ndarray, slots: int, count_from: int) -> tuple[int, int]:
    cls = _load_class_lru()
    hits = acc = 0
    for il in range(trace.shape[1]):
        s = cls([il], N_EXPERT, slots)
        for r in range(trace.shape[0]):
            ids = [int(e) for e in trace[r, il]]
            _, up, _, _ = s.plan(il, ids, len(ids), 0, 0)
            if r >= count_from:
                acc += len(ids)
                hits += len(ids) - up
    return hits, acc


def policy_table(trace: np.ndarray, budgets, layers: int | None = None, with_eldr: bool = True) -> dict:
    nl = layers or trace.shape[1]
    out: dict = {}
    for b in budgets:
        row = {}
        for name, pol, hz in [("LRU", "lru", None), ("LFU", "lfu", None), ("H-OPT-H1", "opt", 1),
                              ("H-OPT-H2", "opt", 2), ("H-OPT-H3", "opt", 3), ("Belady-OPT", "opt", None)]:
            h = a = 0
            for il in range(nl):
                hh, aa = sim_layer(trace[:, il, :], b, pol, hz, PREFILL)
                h += hh
                a += aa
            row[name] = round(h / a, 5)
        if with_eldr:
            h, a = sim_eldr(trace[:, :nl, :], b, PREFILL)
            row["ELDR-ExactClassLRU"] = round(h / a, 5)
        best = max(row["LRU"], row["LFU"], row.get("ELDR-ExactClassLRU", 0))
        gap = row["Belady-OPT"] - best
        row["gap_belady_vs_best_recency_pp"] = round(100 * gap, 2)
        for h in (1, 2, 3):
            row[f"gap_recovered_H{h}"] = round((row[f"H-OPT-H{h}"] - best) / gap, 4) if gap > 1e-9 else None
            g_lru = row["Belady-OPT"] - row["LRU"]
            row[f"gap_recovered_vs_LRU_H{h}"] = round((row[f"H-OPT-H{h}"] - row["LRU"]) / g_lru, 4) if g_lru > 1e-9 else None
        out[str(b)] = row
    return out


# ---------------------------------------------------------------- (a2) draft overlap
def draft_overlap(trace: np.ndarray, positions: int = 8, keep0: float = 0.60, decay: float = 0.04,
                  seed: int = 29) -> dict:
    """Synthetic rejected drafts (ASSUMED quality: keep prob keep0-decay*(d-1)); last-token baseline is real:
    experts of the previous committed row used to predict the row d steps ahead."""
    rng = np.random.default_rng(seed)
    t_n, nl, k = trace.shape
    pop = np.bincount(trace.ravel(), minlength=N_EXPERT).astype(float)
    pop /= pop.sum()
    res = []
    for d in range(1, positions + 1):
        q = max(0.0, keep0 - decay * (d - 1))
        ov_draft = ov_last = n = 0.0
        for t in range(d, t_n):
            tgt = trace[t]
            lt = trace[t - d]
            keep = rng.random((nl, k)) < q
            repl = rng.choice(N_EXPERT, size=(nl, k), p=pop)
            dr = np.where(keep, tgt, repl)
            for il in range(nl):
                ts = set(tgt[il].tolist())
                ov_draft += len(ts & set(dr[il].tolist())) / k
                ov_last += len(ts & set(lt[il].tolist())) / k
                n += 1
        res.append(dict(pos=d, draft_overlap=round(ov_draft / n, 4), last_token_overlap=round(ov_last / n, 4),
                        delta_pp=round(100 * (ov_draft - ov_last) / n, 2)))
    return dict(kind="synthetic_deterministic_drafts_real_last_token_baseline", seed=seed,
                assumed_keep_prob=[keep0, decay], positions=res,
                passes_ge_5pp_all=all(r["delta_pp"] >= 5.0 for r in res),
                note="No archived rejected-draft expert traces exist in data/; drafts synthetic; real INF-50 draft routing traces required to close.")


# ---------------------------------------------------------------- (b) Maya
def maya_crossover(load_factors=(1, 2, 4, 8), cpu_bw=40e9, pcie_bw=25e9, hbm_bw=1.6e12,
                   hot_cap_mib=512, node_local_penalty=1.0) -> dict:
    nbytes = EXPERT_BYTES
    hot_slots = int(hot_cap_mib * MIB // nbytes)
    t_gpu = nbytes / hbm_bw
    t_up = nbytes / (pcie_bw / node_local_penalty) + 10e-6
    rows = []
    for lf in load_factors:
        t_cpu = nbytes / (cpu_bw / lf)
        hstar = t_up / (t_cpu - t_gpu + t_up)
        rows.append(dict(load=lf, t_cpu_cold_us=round(t_cpu * 1e6, 1), t_upload_us=round(t_up * 1e6, 1),
                         t_gpu_hit_us=round(t_gpu * 1e6, 2), breakeven_hot_hit_rate=round(hstar, 4)))
    return dict(hot_cap_mib=hot_cap_mib, hot_slots_total=hot_slots, slots_per_layer=hot_slots // LAYERS,
                assumptions=dict(cpu_per_stream_bw_GBs=cpu_bw / 1e9, pcie4_x16_GBs=pcie_bw / 1e9,
                                 hbm_GBs=hbm_bw / 1e9, model="B = h*t_gpu+(1-h)*(t_cpu+t_up); A = t_cpu; h*=t_up/(t_cpu-t_gpu+t_up)"),
                rows=rows)


class ShardOwnership:
    """Global exactly-once ownership: every (layer, expert) shard has exactly one owner."""

    def __init__(self, n_layers=LAYERS, n_expert=N_EXPERT, nodes=4):
        self.owner = {(ly, e): ("node", (ly * n_expert + e) % nodes) for ly in range(n_layers) for e in range(n_expert)}
        self.home = dict(self.owner)
        self.n_layers, self.n_expert = n_layers, n_expert

    def migrate(self, shard, src, dst):
        if self.owner.get(shard) != src:
            raise AssertionError(f"single-owner violation: {shard} owned by {self.owner.get(shard)}, not {src}")
        self.owner[shard] = dst

    def promote(self, shard, gpu=("gpu", 0)):
        self.migrate(shard, self.owner[shard], gpu)

    def demote(self, shard):
        self.migrate(shard, self.owner[shard], self.home[shard])

    def check(self) -> dict:
        n = self.n_layers * self.n_expert
        if len(self.owner) != n:
            raise AssertionError(f"shard count {len(self.owner)} != {n}")
        cnt: dict = {}
        for o in self.owner.values():
            cnt[o] = cnt.get(o, 0) + 1
        if sum(cnt.values()) != n:
            raise AssertionError("ownership does not partition shards")
        return dict(shards=n, owners={f"{k[0]}{k[1]}": v for k, v in sorted(cnt.items())})


def replay_hot_with_ownership(trace: np.ndarray, hot_total: int) -> dict:
    """LRU hot tier (hot_total slots spread evenly over layers) with move-semantics ownership checks."""
    per = max(1, hot_total // trace.shape[1])
    own = ShardOwnership()
    hits = acc = 0
    for il in range(trace.shape[1]):
        res: dict[int, int] = {}
        for t in range(PREFILL, trace.shape[0]):
            done = set()
            for e in map(int, trace[t, il]):
                acc += 1
                if e in res:
                    hits += 1
                    res[e] = t
                    done.add(e)
            for e in map(int, trace[t, il]):
                if e in res:
                    continue
                if len(res) >= per:
                    cand = [r for r in res if r not in done]
                    if not cand:
                        continue
                    v = min(cand, key=lambda r: res[r])
                    del res[v]
                    own.demote((il, v))
                res[e] = t
                done.add(e)
                own.promote((il, e))
    summary = own.check()
    return dict(hot_slots_per_layer=per, hit_rate=round(hits / acc, 5), ownership=summary, invariant_ok=True)


def window_union_stats(trace: np.ndarray, windows=(2, 3, 4, 5), trigger_pct=20.0) -> dict:
    out = {}
    for w in windows:
        un = []
        for t in range(PREFILL, trace.shape[0] - w + 1, w):
            for il in range(trace.shape[1]):
                un.append(len(set(trace[t:t + w, il, :].ravel().tolist())))
        un = np.array(un, dtype=float)
        naive = w * TOPK
        drop = 100 * (1 - un / naive)
        out[str(w)] = dict(mean_union=round(float(un.mean()), 3), p50=float(np.percentile(un, 50)),
                           p90=float(np.percentile(un, 90)), naive_sum=naive,
                           mean_drop_pct=round(float(drop.mean()), 2),
                           frac_windows_drop_ge_trigger=round(float((drop >= trigger_pct).mean()), 4),
                           m5_trigger_fires=bool(drop.mean() >= trigger_pct))
    return dict(trigger_pct=trigger_pct, defn="drop = 1 - |union over verify window| / (rows*top_k)", windows=out)


# ---------------------------------------------------------------- (c) Basalt
def synth_scores(k: int = TOPK, decay: float = 0.55) -> np.ndarray:
    return 0.9 * decay ** np.arange(k)  # ASSUMED rank-ordered gate scores (trace stores ids only)


def tail_filter(scores: np.ndarray, resident: np.ndarray, share_thr: float, gap_thr: float,
                enabled: bool = False, renormalize: bool = False):
    """Default OFF. Fixed denominator D = sum(original selected scores).
    Drop a MISS expert if its share s/D < share_thr, while cumulative dropped mass/D <= gap_thr (tail first).
    Returns (keep_mask, weights, dropped_mass_fraction)."""
    d = float(scores.sum())
    keep = np.ones(len(scores), bool)
    if not enabled:
        return keep, scores / d, 0.0
    dropped = 0.0
    for i in np.argsort(scores):
        sh = scores[i] / d
        if (not resident[i]) and sh < share_thr and dropped + sh <= gap_thr:
            keep[i] = False
            dropped += sh
    w = scores / d
    w = np.where(keep, w, 0.0)
    if renormalize and keep.any():
        w = w / w.sum()
    return keep, w, dropped


def basalt_points(trace: np.ndarray, slots: int, grid, kld_bounds=(0.008, 0.05, 0.15)) -> dict:
    sc = synth_scores()
    base = None
    pts = []
    for share, gap, en in [(0.0, 0.0, False)] + [(s, g, True) for s, g in grid]:
        hits = acc = dropped_acc = 0
        kld_sum = 0.0
        ntok = 0
        for il in range(trace.shape[1]):
            res: dict[int, int] = {}
            for t in range(trace.shape[0]):
                step = [int(e) for e in trace[t, il]]
                resid = np.array([e in res for e in step])
                keep, _, dm = tail_filter(sc, resid, share, gap, en)
                if t >= PREFILL:
                    kld_sum += -math.log(1.0 - dm) if dm < 1 else 50.0
                    ntok += 1
                done = {e for e, k_, r_ in zip(step, keep, resid) if r_}
                for e, k_ in zip(step, keep):
                    if t >= PREFILL:
                        acc += 1
                        if e in res:
                            hits += 1
                        elif not k_:
                            dropped_acc += 1
                    if e in res:
                        res[e] = t
                    elif k_:
                        if len(res) >= slots:
                            cand = [r for r in res if r not in done]
                            if not cand:
                                continue
                            del res[min(cand, key=lambda r: res[r])]
                        res[e] = t
                        done.add(e)
        p = dict(share=share, gap=gap, enabled=en, hit_rate=round(hits / acc, 5),
                 miss_rate=round(1 - hits / acc, 5), dropped_miss_rate=round(dropped_acc / acc, 5),
                 kld_proxy_nats=round(kld_sum / ntok, 5))
        if not en:
            base = p
        pts.append(p)
    ops = {}
    for kb in kld_bounds:
        ok = [p for p in pts if p["enabled"] and p["kld_proxy_nats"] <= kb]
        best = min(ok, key=lambda p: p["miss_rate"]) if ok else None
        ops[str(kb)] = best
    return dict(slots=slots, default_enabled=False, baseline=base, points=pts, best_under_kld_bound=ops,
                kld_note="KLD is a proxy -ln(1-dropped_gate_mass) on ASSUMED rank scores (trace has ids only); real KLD needs MI210/CPU logit parity. Guard: 0.008 nats.")


def dual_stats(trace: np.ndarray, slots: int, n_rej: int = 2, accept_every: int = 1, seed: int = 7) -> dict:
    """LFU cache learning from (a) all executed (demand) rows incl. rejected drafts, (b) accepted rows only.
    Each verify window executes 1 committed real row + n_rej synthetic rejected rows (deterministic)."""
    rng = np.random.default_rng(seed)
    res_hits = {}
    for mode in ("demand_all_rows", "accepted_only"):
        hits = acc = 0
        for il in range(trace.shape[1]):
            res: set[int] = set()
            heat_dem: dict[int, int] = {}
            heat_acc: dict[int, int] = {}
            r2 = np.random.default_rng(seed + il)
            for t in range(trace.shape[0]):
                rows = [(list(map(int, trace[t, il])), True)]
                for _ in range(n_rej):
                    rows.append((r2.choice(N_EXPERT, TOPK, replace=False).tolist(), False))
                for ids, accepted in rows:
                    heat = heat_dem if mode == "demand_all_rows" else heat_acc
                    done = {e for e in ids if e in res}
                    for e in ids:
                        if accepted and t >= PREFILL:
                            acc += 1
                            hits += e in res
                        if e not in res:
                            if len(res) >= slots:
                                cand = [r for r in res if r not in done]
                                if not cand:
                                    continue
                                res.discard(min(cand, key=lambda r: (heat.get(r, 0), r)))
                            res.add(e)
                            done.add(e)
                    for e in ids:
                        heat_dem[e] = heat_dem.get(e, 0) + 1
                        if accepted:
                            heat_acc[e] = heat_acc.get(e, 0) + 1
        res_hits[mode] = round(hits / acc, 5)
    _ = rng
    return dict(slots=slots, n_rejected_rows_per_window=n_rej, accepted_row_hit_rate=res_hits,
                delta_pp_accepted_minus_demand=round(100 * (res_hits["accepted_only"] - res_hits["demand_all_rows"]), 2),
                note="Rejected rows synthetic uniform-random expert sets (deterministic seed); both rows load experts (pollution), only eviction heat differs.")


# ---------------------------------------------------------------- main
def build_report(budgets=(39, 64, 96), layers: int | None = None, with_eldr: bool = True, fast: bool = False) -> dict:
    prov, tables = {}, {}
    traces = {}
    for dom in ("code", "prose"):
        tr, p = load_trace(dom)
        traces[dom] = tr
        prov[dom] = dict(path=str(p), sha256=sha256(p), shape=[ROWS, LAYERS, TOPK], n_experts=N_EXPERT)
        tables[dom] = policy_table(tr, budgets, layers, with_eldr)
    code = traces["code"]
    sub = code[:, :layers, :] if layers else code
    hot = maya_crossover()
    hot_hits = {d: replay_hot_with_ownership(traces[d][:, :layers, :] if layers else traces[d], hot["hot_slots_total"])
                for d in traces}
    for r in hot["rows"]:
        r["measured_hot_hit_lru"] = {d: hot_hits[d]["hit_rate"] for d in hot_hits}
        r["hot_wins_lru"] = {d: hot_hits[d]["hit_rate"] >= r["breakeven_hot_hit_rate"] for d in hot_hits}
    grid = [(0.05, 0.02), (0.10, 0.05), (0.15, 0.10), (0.20, 0.15), (0.30, 0.25)]
    return dict(
        task="DS41F-HOPT-BELADY-AND-MAYA-REPLAY-1", date="2026-12-29",
        scope=dict(ssd_tier="REMOVED (D2): %.1f GiB experts fit %.0f GB host DDR5" % (EXPERT_TOTAL_GIB, HOST_DDR5_GB),
                   gpu_contact="none", eval_rows=f"rows>={PREFILL} decode only; prefill warms cache", trace_provenance=prov,
                   absent_trace_subtypes=["INF-50 rejected-draft expert routing", "per-token gate scores/weights", "Q38FN raw shards (archive path missing)"],
                   replacement="synthetic deterministic validation, seeds fixed, labelled per section"),
        a_policy_hit_rates=tables,
        a_draft_overlap=draft_overlap(sub[:300] if fast else sub),
        b_maya=dict(crossover=hot, hot_tier_ownership_replay=hot_hits,
                    verify_window_union=window_union_stats(sub)),
        c_basalt=dict(pr5179=basalt_points(code[:, :layers or LAYERS, :] if not fast else code[:, :4, :], 39, grid),
                      dual_stats=dual_stats(code[:, :layers or 8, :], 39)),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--no-eldr", action="store_true")
    a = ap.parse_args(argv)
    rep = build_report(layers=a.layers, with_eldr=not a.no_eldr)
    s = json.dumps(rep, indent=1)
    assert len(s) < 200_000
    Path(a.out).write_text(s)
    print(f"wrote {a.out} ({len(s)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
