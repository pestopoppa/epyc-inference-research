#!/usr/bin/env python3
"""MOE-CACHE-STRATA-HEAT-REPLAY-1: Strata integer-heat cache vs ExactClassLRU on real DS41F traces.

Pure Python + NumPy, offline, no GPU contact.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TRACE_ROOT = Path("/mnt/raid0/llm/epyc-inference-research/data/ds41-verify-20261204/traces")
Q38FN_PATH = "/mnt/raid0/llm/archive/scratch-evidence-20261125/roi-prep-20261023/INF-72-RT1/results"
ROWS, LAYERS, TOPK, N_EXPERT = 1088, 40, 6, 384
EXPERT_BYTES = 3342336  # 3.1875 MiB MXFP4 expert payload
MB = 1.0 / (1024 * 1024)
BUDGETS = [32, 39, 48, 64, 96, 128]
SPLITS = [(0, 1088), (256, 832), (512, 576)]
DOMAINS = ["code", "prose"]
DECAY_ROWS = 128
WARM_MIN_CHUNK = 128
WARM_MAX_SWAPS = 64
WARM_MARGIN = 2
ASYNC_BUDGET = 4
GATE_PCT = 5.0


def load_trace(domain: str) -> np.ndarray:
    p = TRACE_ROOT / domain / "shard-000000" / "routing_trace.ids.i16"
    return np.fromfile(p, dtype=np.int16).reshape(ROWS, LAYERS, TOPK).astype(np.int64)


def _load_exact_lru():
    path = REPO / "scripts" / "benchmark" / "moe_cache_keep_eldr.py"
    spec = importlib.util.spec_from_file_location("moe_cache_keep_eldr_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.ExactClassLRU


def calibration_order(trace: np.ndarray, layer: int) -> list[int]:
    """Experts for a layer sorted by descending count (ties: lower id)."""
    cnt = np.bincount(trace[:, layer, :].ravel(), minlength=N_EXPERT)
    return [int(e) for e in sorted(range(N_EXPERT), key=lambda e: (-cnt[e], e))]


class StrataLayer:
    """One layer of nc_live_cache.hpp: prompt/heat/last_use, clock, slots, 1 spare, pending."""

    def __init__(self, n_active: int, n_expert: int = N_EXPERT, resident: list[int] | None = None):
        self.n_expert = n_expert
        self.n_active = n_active
        self.prompt = [0] * n_expert
        self.heat = [0] * n_expert
        self.last_use = [0] * n_expert
        self.clock = 0
        self.slots = [-1] * (n_active + 1)  # physical slot -> expert (-1 empty)
        self.spare = n_active
        self.where: dict[int, int] = {}
        self.pending = -1
        if resident:
            for s, e in enumerate(resident[:n_active]):
                self.slots[s] = e
                self.where[e] = s

    def observe_prefill(self, ids) -> None:
        for e in ids:
            self.prompt[e] += 1

    def warm_score(self, e: int) -> int:
        return self.prompt[e] + 2 * self.heat[e]

    def warm_prefill(self, chunk_rows: int) -> int:
        """Staged-slab warming; returns number of swaps."""
        if chunk_rows < WARM_MIN_CHUNK:
            return 0
        cands = sorted(
            (e for e in range(self.n_expert) if e not in self.where and self.prompt[e] > 0),
            key=lambda e: -self.warm_score(e),
        )
        phys = [s for s in range(len(self.slots)) if s != self.spare]
        # remove nothing for empties: empty slot has warm -1; reverse resident order, stable ascending
        victims = sorted(reversed(phys), key=lambda s: -1 if self.slots[s] < 0 else self.warm_score(self.slots[s]))
        swaps = 0
        for cand, vs in zip(cands, victims):
            if swaps >= WARM_MAX_SWAPS:
                break
            vw = -1 if self.slots[vs] < 0 else self.warm_score(self.slots[vs])
            if self.warm_score(cand) < vw + WARM_MARGIN:
                break
            old = self.slots[vs]
            if old >= 0:
                del self.where[old]
            self.slots[vs] = cand
            self.where[cand] = vs
            swaps += 1
        return swaps

    def _victim(self, cand_heat: int) -> int:
        best, best_key = -1, None
        for s in range(len(self.slots) - 1, -1, -1):
            if s == self.spare:
                continue
            e = self.slots[s]
            if e < 0 or self.last_use[e] == self.clock:
                continue
            key = (self.heat[e], self.last_use[e])
            if best_key is None or key < best_key:
                best, best_key = s, key
        if best < 0 or cand_heat <= best_key[0]:
            return -1
        return best

    def poll(self) -> int:
        """Publish completed pending transfer; return 1 if published."""
        if self.pending < 0:
            return 0
        cand, self.pending = self.pending, -1
        if cand in self.where:
            return 0
        vs = self._victim(self.heat[cand])
        if vs < 0:
            return 0
        old = self.slots[vs]
        del self.where[old]
        self.slots[vs] = -1
        sp = self.spare
        self.slots[sp] = cand
        self.where[cand] = sp
        self.spare = vs
        return 1

    def observe_decode(self, ids, tokens: int = 1) -> None:
        if (self.clock + tokens) // DECAY_ROWS != self.clock // DECAY_ROWS:
            self.heat = [h >> 1 for h in self.heat]
        self.clock += tokens
        for e in ids:
            self.heat[e] += 1
            self.last_use[e] = self.clock

    def choose(self, misses_sorted: list[int]) -> int:
        """Return expert to admit (async), or -1."""
        if self.pending >= 0 or not misses_sorted:
            return -1
        cand = misses_sorted[0]
        for e in misses_sorted[1:]:
            if self.heat[e] > self.heat[cand]:
                cand = e
        if self.heat[cand] < 2:
            return -1
        if self._victim(self.heat[cand]) < 0:
            return -1
        return cand


def round_quota(visit: int, offset: int, n_layers: int, limit: int = ASYNC_BUDGET) -> int:
    """Cumulative admissions allowed after layer visit `visit` (rotating offset)."""
    return ((visit + 1 + offset) * limit) // n_layers - (offset * limit) // n_layers


def run_strata(trace, n_active, prefill, calib, chunk=128):
    layers = [StrataLayer(n_active, resident=calib[il][:n_active]) for il in range(LAYERS)]
    swap_prefill = 0
    for r0 in range(0, prefill, chunk):
        r1 = min(prefill, r0 + chunk)
        for il, L in enumerate(layers):
            for r in range(r0, r1):
                L.observe_prefill(trace[r, il])
            swap_prefill += L.warm_prefill(r1 - r0)
    inv = miss = adm = 0
    offset = 0
    for r in range(prefill, ROWS):
        used = 0
        for il, L in enumerate(layers):
            adm += L.poll()
            ids = [int(e) for e in trace[r, il]]
            L.observe_decode(ids)
            ms = sorted({e for e in ids if e not in L.where})
            inv += len(ids)
            miss += len(ms)
            if used < round_quota(il, offset, LAYERS):
                c = L.choose(ms)
                if c >= 0:
                    L.pending = c
                    used += 1
        offset = (offset + 1) % LAYERS
    n_async = adm
    return dict(inv=inv, miss=miss, swaps_published=adm, prefill_swaps=swap_prefill,
                bytes=EXPERT_BYTES * (miss + n_async + swap_prefill),
                bytes_decode=EXPERT_BYTES * (miss + n_async))


def run_classlru(trace, n_slots, prefill, calib):
    cls = _load_exact_lru()
    sims = []
    for il in range(LAYERS):
        s = cls([il], N_EXPERT, n_slots)
        for slot, e in enumerate(calib[il][:n_slots]):
            key = il * N_EXPERT + e
            s.key_of[slot] = key
            s.slot_map[il][e] = slot
            s.crf[key] = 0.0
            s.last_use[key] = 0
        s.n_filled = n_slots
        sims.append(s)
    inv = miss = up_pre = 0
    for r in range(ROWS):
        for il, s in enumerate(sims):
            ids = [int(e) for e in trace[r, il]]
            hits, up, _, uniq = s.plan(il, ids, TOPK, 0, 0)
            if r < prefill:
                up_pre += up
            else:
                inv += len(ids)
                miss += up
    return dict(inv=inv, miss=miss, swaps_published=0, prefill_swaps=up_pre,
                bytes=EXPERT_BYTES * (miss + up_pre), bytes_decode=EXPERT_BYTES * miss)


def _job(args):
    domain, budget, prefill = args
    other = "prose" if domain == "code" else "code"
    cal_tr = load_trace(other)
    calib = [calibration_order(cal_tr, il) for il in range(LAYERS)]
    tr = load_trace(domain)
    return dict(
        domain=domain, budget=budget, prefill=prefill, decode=ROWS - prefill,
        classlru=run_classlru(tr, budget, prefill, calib),
        strata_equal_total=run_strata(tr, budget - 1, prefill, calib),
        strata_equal_active=run_strata(tr, budget, prefill, calib),
    )


def _fin(d):
    return dict(
        invocations=d["inv"], misses=d["miss"],
        miss_rate=round(d["miss"] / max(1, d["inv"]), 6),
        admitted_swaps=d["swaps_published"], prefill_swaps=d["prefill_swaps"],
        transfer_mb=round(d["bytes"] * MB, 3),
        decode_transfer_mb=round(d["bytes_decode"] * MB, 3),
    )


def _red(base, new):
    return round(100.0 * (base - new) / base, 4) if base else 0.0


def build_report(workers: int = 2) -> dict:
    jobs = [(d, b, p) for d in DOMAINS for b in BUDGETS for p, _ in SPLITS]
    with Pool(workers) as pool:
        raw = pool.map(_job, jobs)
    rows = []
    for r in raw:
        c, s, a = r["classlru"], r["strata_equal_total"], r["strata_equal_active"]
        row = dict(domain=r["domain"], budget=r["budget"], prefill=r["prefill"], decode=r["decode"],
                   classlru=_fin(c), strata_equal_total_hbm_slots=_fin(s), strata_equal_active_slots_diagnostic=_fin(a))
        for tag, x in (("equal_total_hbm_slots", s), ("equal_active_slots_diagnostic", a)):
            mr = _red(c["miss"] / max(1, c["inv"]), x["miss"] / max(1, x["inv"]))
            br = _red(c["bytes_decode"], x["bytes_decode"])
            row[f"{tag}_total_transfer_reduction_pct_info"] = _red(c["bytes"], x["bytes"])
            row[f"{tag}_miss_rate_reduction_pct"] = mr
            row[f"{tag}_transfer_reduction_pct"] = br
            row[f"{tag}_passes_gate"] = bool(mr >= GATE_PCT or br >= GATE_PCT)
        rows.append(row)
    gate_rows = [r for r in rows if r["budget"] == 39]
    go = all(r["equal_total_hbm_slots_passes_gate"] for r in gate_rows)
    q38 = Path(Q38FN_PATH).exists()
    return dict(
        task="MOE-CACHE-STRATA-HEAT-REPLAY-1",
        status="PARTIAL_DS41F_COMPLETE_Q38FN_SHARDS_ABSENT" if not q38 else "DS41F_COMPLETE_Q38FN_NOT_REPLAYED",
        ds41f_verdict="GO_DS41F" if go else "STOP_DS41F",
        q38fn_raw_traces_present=q38,
        provenance=dict(
            ds41f_shape=[ROWS, LAYERS, TOPK], n_experts=N_EXPERT, expert_bytes_mb=round(EXPERT_BYTES * MB, 4),
            expert_size_note="3.1875 MiB MXFP4 expert payload (Strata e26 figure, assumed for DS41F)",
            q38fn_missing_path=Q38FN_PATH, warm_start="cross-domain calibration (other domain's full-trace counts); same for both policies",
            budget_semantics="B = per-layer slots; strata_equal_total uses B-1 active + 1 spare; classlru uses B active",
            miss_rate_scope="decode rows only; gate transfer bytes = decode-phase miss reads + published async swaps (prefill swaps/uploads reported separately in total transfer_mb; ClassLRU prefill uploads are not a like-for-like staged-slab cost)",
            gate_rule=f">= {GATE_PCT}% miss-rate OR transfer reduction vs ClassLRU at equal total HBM, all 3 splits x 2 domains at B=39",
        ),
        mi210_followon_guard=dict(kld_nats_max=0.008, base_equals_mtp_parity_required=True,
                                  nc_unit_test_has_kld_gate=False, nc_unit_test_has_base_mtp_parity_gate=False,
                                  note="Replay only; MI210 KLD and Base==MTP parity remain mandatory follow-on gates."),
        gate_rows_b39=[{k: r[k] for k in ("domain", "prefill", "equal_total_hbm_slots_miss_rate_reduction_pct",
                                          "equal_total_hbm_slots_transfer_reduction_pct",
                                          "equal_total_hbm_slots_passes_gate")} for r in gate_rows],
        n_configs_pass_equal_total=sum(r["equal_total_hbm_slots_passes_gate"] for r in rows),
        n_configs=len(rows),
        rows=rows,
    )


def render_md(rep: dict) -> str:
    L = [f"# {rep['task']}", "", f"- status: `{rep['status']}`", f"- ds41f_verdict: `{rep['ds41f_verdict']}`",
         f"- q38fn_raw_traces_present: {str(rep['q38fn_raw_traces_present']).lower()} (not fabricated; missing path in JSON provenance)",
         f"- configs passing equal-total gate: {rep['n_configs_pass_equal_total']}/{rep['n_configs']}",
         "- MI210 guard: KLD < 0.008 nats + Base==MTP parity; nc_unit_test.cpp has neither.", "",
         "Gate = >=5% miss-rate OR transfer-bytes reduction vs ExactClassLRU at equal total HBM slots (Strata = B-1 + 1 spare).", "",
         "| domain | B | prefill | CLRU miss | Strata miss | dMiss% | dBytes% | gate | active-slots dMiss% (diag) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        L.append(f"| {r['domain']} | {r['budget']} | {r['prefill']} | {r['classlru']['miss_rate']} | "
                 f"{r['strata_equal_total_hbm_slots']['miss_rate']} | {r['equal_total_hbm_slots_miss_rate_reduction_pct']} | "
                 f"{r['equal_total_hbm_slots_transfer_reduction_pct']} | {r['equal_total_hbm_slots_passes_gate']} | "
                 f"{r['equal_active_slots_diagnostic_miss_rate_reduction_pct']} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-md", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    rep = build_report(a.workers)
    Path(a.output_json).write_text(json.dumps(rep, indent=1) + "\n")
    Path(a.output_md).write_text(render_md(rep))
    print(rep["status"], rep["ds41f_verdict"], rep["n_configs_pass_equal_total"], "/", rep["n_configs"])


if __name__ == "__main__":
    main()
