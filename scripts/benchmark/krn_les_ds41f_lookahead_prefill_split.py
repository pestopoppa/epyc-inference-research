"""Offline proxy study. Run as a module with the GGUF conversion environment."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from scripts.benchmark import ds41f_lumi_tundra_hbm_replay as base
from scripts.benchmark.v141_moe_expert_grouping_ab import build_plan, should_group

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/krn_les_ds41f_lookahead_prefill_split"
TASK = "KRN-LES-DS41F-LOOKAHEAD-AND-PREFILL-SPLIT-1"
TAPS = ROOT / "data/2026-12-27/DS41F-1214-DFLASH2-STAGE1B-V2-DUMP-RECEIPT.json"
WIDTHS = (6, 8, 12, 16, 24)
SEED = 5139

# A single output row, multiplied by N distinct signed int8 vectors. Both
# schedules consume identical packed bytes and perform identical reductions.
BENCH = r"""
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <sched.h>
using namespace std;
constexpr int K=7168, B=K/32;
alignas(64) unsigned char packed[B*18];
alignas(64) signed char x[64][K];
alignas(64) int sums[64][B];
struct Block { __m256i q; float d, m; };
Block tmp[B];
float out[2][64];
template<bool mx> inline Block expand(int b) {
    auto p=packed+(mx ? 17*b : 144*(b/8));
    int j=b%8;
    auto bytes=_mm_loadu_si128((__m128i*)(p+1));
    float d,m;
    if(mx) {
        d=_mm_castsi128_ps(_mm_cvtsi32_si128((int(*p)-1)<<23))[0];
        m=12*d;
    } else {
        auto s=p+4;
        int a=j<4?s[j]&63:(s[j+4]&15)|((s[j-4]>>6)<<4);
        int z=j<4?s[j+4]&63:(s[j+4]>>4)|((s[j]>>6)<<4);
        d=a*_cvtsh_ss(p[0]+256*p[1]);
        m=z*_cvtsh_ss(p[2]+256*p[3]);
        auto h=_mm256_loadu_si256((__m256i*)(p+16+32*(j/2)));
        if(j&1) h=_mm256_srli_epi16(h,4);
        return {_mm256_and_si256(h,_mm256_set1_epi8(15)),d,m};
    }
    auto q=_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(bytes,4),bytes),
                             _mm256_set1_epi8(15));
    auto lut=_mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0);
    return {_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut),q),d,m};
}
template<bool mx,bool once> __attribute__((noinline)) void run(int n,int blocks) {
    if(once) for(int b=0;b<blocks;b++) tmp[b]=expand<mx>(b);
    for(int i=0;i<n;i++) {
        __m512 sum=_mm512_setzero_ps();
        float adjust=0;
        for(int b=0;b<blocks;b+=2) {
            Block a=once?tmp[b]:expand<mx>(b), c=once?tmp[b+1]:expand<mx>(b+1);
            auto w=_mm512_inserti64x4(_mm512_castsi256_si512(a.q),c.q,1);
            auto v=_mm512_load_si512(x[i]+32*b);
            auto dots=_mm512_dpbusd_epi32(_mm512_setzero_si512(),w,v);
            auto scale=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(a.d),_mm512_set1_ps(c.d));
            sum=_mm512_fmadd_ps(scale,_mm512_cvtepi32_ps(dots),sum);
            adjust+=a.m*sums[i][b]+c.m*sums[i][b+1];
        }
        out[once][i]=_mm512_reduce_add_ps(sum)-adjust;
    }
}
void flush(void* p,int bytes) {
    for(int j=0;j<bytes;j+=64) _mm_clflushopt((char*)p+j);
}
int main() {
    mt19937 rng(5139);
    for(int i=0;i<64;i++) for(int k=0;k<K;k++)
        sums[i][k/32]+=(x[i][k]=int(rng()%255)-127);
    for(bool mx:{true,false}) {
        for(auto& c:packed) c=rng();
        if(mx) { for(int b=0;b<B;b++) packed[17*b]=121+rng()%8; }
        else for(int b=0;b<B;b+=8) {
            auto p=packed+b*18;
            p[0]=p[2]=0; p[1]=0x20; p[3]=0x24;
        }
        for(int k:{7168,2048}) for(int cold:{0,1}) for(int n=1;n<=64;n++) {
            double t[2][31];
            for(int r=0;r<31;r++) for(int arm=0;arm<2;arm++) {
                int once=arm^(r%2);
                auto f=mx?(once?run<true,true>:run<true,false>):
                          (once?run<false,true>:run<false,false>);
                f(n,k/32);
                if(cold) {
                    flush(packed,k/32*(mx?17:18)); flush(tmp,k/32*sizeof(Block));
                    for(int i=0;i<n;i++) { flush(x[i],k); flush(sums[i],k/8); }
                    _mm_mfence();
                }
                auto start=chrono::steady_clock::now();
                f(n,k/32);
                auto end=chrono::steady_clock::now();
                t[once][r]=chrono::duration<double,nano>(end-start).count();
            }
            for(int i=0;i<n;i++) if(out[0][i]!=out[1][i]) return 2;
            printf("%s %d %d %d",mx?"MXFP4":"Q4_K",k,cold,n);
            for(auto& a:t) { sort(a,a+31); printf(" %.0f %.0f %.0f",a[7],a[15],a[23]); }
            puts("");
        }
    }
}
"""


def crossover(direct, once):
    """First integer N at which decode-once wins through the end of the sweep."""
    loses = np.flatnonzero(np.asarray(once) >= np.asarray(direct))
    start = int(loses[-1]) + 2 if len(loses) else 1
    return start if start <= len(direct) else None


def micro():
    if not set(os.sched_getaffinity(0)) <= set(range(32, 40)):
        raise RuntimeError("Pin to Node 1 cores 32-39")
    flags = ["g++", "-O3", "-march=native", "-std=c++17", "-x", "c++", "-"]
    with tempfile.TemporaryDirectory() as d:
        exe = d + "/row"
        subprocess.run([*flags, "-o", exe], input=BENCH, text=True, check=True)
        lines = subprocess.check_output(["taskset", "-c", "32", exe], text=True)
    results = {}
    for line in lines.splitlines():
        fmt, k, cold, n, *values = line.split()
        name = f"{fmt}_{k}_{'cold' if int(cold) else 'warm'}"
        rows = results.setdefault(name, {"ns": []})["ns"]
        assert int(n) == len(rows) + 1
        rows.append(list(map(int, values)))
    for cell in results.values():
        a = np.array(cell["ns"])
        cell["sustained_N"] = crossover(a[:, 1], a[:, 4])
        wins = np.flatnonzero(a[:, 4] < a[:, 1])
        cell["first_N"] = int(wins[0]) + 1 if len(wins) else None
        # Least-squares cost = fixed decode/setup + N * row dot cost.
        fits = np.polyfit(np.arange(1, 65), a[:, [1, 4]], 1)
        cell["ns_slope_intercept"] = fits.T.tolist()
    return dict(
        cpu=next(
            s.split(":")[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        core=32,
        flags=flags,
        compiler=subprocess.getoutput("g++ -dumpfullversion"),
        protocol="N=1..64, 31 alternating pairs, ns [direct q1 median q3, once q1 median q3]. Warm prime or CLFLUSHOPT weights, scratch, vectors and sums. Precomputed activation sums, unit activation scale. Numeric equality checked.",
        cells=results,
    )


def predict(train, test, experts):
    """Sum empirical conditional inclusion probabilities, stable ID ties."""
    ranks = []
    for layer in range(train.shape[1] - 1):
        a, b = train[:, layer], train[:, layer + 1]
        counts = np.zeros((experts, experts))
        np.add.at(counts, (a[:, :, None], b[:, None, :]), 1)
        freq = np.bincount(a.ravel(), minlength=experts)
        conditional = counts / np.maximum(1, freq[:, None])
        conditional[freq == 0] = np.bincount(b.ravel(), minlength=experts) / len(b)
        scores = conditional[test[:, layer]].sum(axis=1)
        ranks.append(np.argsort(-scores, axis=1, kind="stable")[:, : max(WIDTHS)])
    return np.stack(ranks, axis=1)


def cache_hits(rows, capacity, policy="lru", forecasts=None):
    """Empty per window. Probe a whole top-k before admitting demand misses."""
    slots = {}
    hits = loads = clock = 0

    def touch(e):
        nonlocal clock
        clock += 1
        if e not in slots and len(slots) == capacity:
            del slots[min(slots, key=slots.get)]
        count = slots.get(e, (0, 0))[0] + 1 if policy == "lfu" else 0
        slots[e] = (count, clock)

    for i, row in enumerate(rows):
        if forecasts is not None:
            for e in forecasts[i, ::-1]:
                loads += e not in slots
                touch(e)
        hits += sum(e in slots for e in row)
        for e in row:
            touch(e)
    return hits, loads


def gate(rate, windows, matched):
    if windows < 200 or not matched:
        return "UNVERIFIED"
    return "PASS" if rate >= 0.75 else "FAIL"


def decode(train, test):
    pred = predict(train, test, base.N_EXPERTS)
    result = {}
    for m in WIDTHS:
        correct = (test[:, 1:, :, None] == pred[:, :, :m][:, :, None, :]).any(axis=-1)
        result[f"recall_{m}"] = int(correct.sum())
    for method in ["lru", "lfu", *WIDTHS]:
        hits = loads = 0
        for layer, rows in enumerate(test.transpose(1, 0, 2)):
            f = pred[:, layer - 1, :method] if layer and isinstance(method, int) else None
            h, fills = cache_hits(rows, base.SLOTS_PER_LAYER, method, f)
            hits += h
            loads += fills
        result[f"hits_{method}"] = hits
        result[f"loads_{method}"] = loads
    return result


def split(counts, hot, tokens, launch=5.0):
    """Host input/output, one H2D and D2H vector per token if GPU active."""
    p = base.PRICING
    cpu = counts[(counts > 0) & ~hot]
    gpu = counts[(counts > 0) & hot]
    size = base.ACTIVATION_BYTES
    gather = 2 * size * counts.sum() / (1000 * p.ddr5_bw_gb_s)
    join = size * (counts.sum() + tokens) / (1000 * p.ddr5_bw_gb_s)
    host = sum(p.cpu_expert_us(base.EXPERT_BYTES, int(n)) for n in cpu)
    device = sum(p.gpu_expert_us(base.EXPERT_BYTES, int(n)) for n in gpu)
    dma = 2 * size * tokens if len(gpu) else 0
    lane = p.pcie_copy_us(dma)
    ddr = (len(cpu) * base.EXPERT_BYTES + dma) / (1000 * p.ddr5_bw_gb_s)
    dispatch = launch if len(gpu) else 0
    critical = max(host, dispatch + lane + device, ddr, lane)
    return dict(
        unique=len(cpu) + len(gpu),
        gpu_unique=len(gpu),
        peak=counts.max(),
        gather=gather,
        cpu=host,
        gpu=device,
        launch=dispatch,
        join=join,
        shared_ddr=ddr,
        pcie=lane,
        split=gather + critical + join,
        legacy_layer_us=base.layer_us(len(cpu), len(gpu), 0, p),
    )


def fanout(train, test, simulated):
    """Prefix chunks per window/layer. Counterfactual retains the 256 hottest IDs."""
    rng = np.random.default_rng(SEED)
    values = {2**i: [] for i in range(10)}
    for layer, rows in enumerate(test.transpose(1, 0, 2)):
        hist = np.bincount(train[:, layer].ravel(), minlength=base.N_EXPERTS)
        order = np.argsort(-hist, kind="stable")
        if simulated:
            weights = hist[order[:256]] + 0.5
            rows = np.array(
                [rng.choice(256, 8, replace=False, p=weights / weights.sum()) for _ in range(512)]
            )
            order = np.arange(256)
        hot = np.zeros(len(order), bool)
        hot[order[: len(order) * 6 // 40]] = True
        for n, bucket in values.items():
            chunk = rows[:n].tolist()
            plan = build_plan(chunk, len(order))
            counts = np.bincount(rows[:n].ravel(), minlength=len(order))
            assert plan.U == np.count_nonzero(counts)
            bucket.append(
                dict(
                    **split(counts, hot, n),
                    group=should_group(chunk, len(order)),
                    reuse=plan.reuse_ratio,
                )
            )
    return {
        n: {k: float(np.mean([v[k] for v in group])) for k in group[0]}
        for n, group in values.items()
    }


def quant(x):
    blocks = x.reshape(len(x), -1, 32)
    d = np.max(abs(blocks), axis=-1, keepdims=True) / 127
    q = np.rint(np.divide(blocks, d, out=np.zeros_like(blocks), where=d != 0))
    return (q * d.astype(np.float16).astype(np.float32)).reshape(x.shape)


def boundary(ref, approx):
    """Compare output codes on a common FP32 reference grid."""
    a = ref.reshape(len(ref), -1, 32)
    b = approx.reshape(a.shape)
    step = np.max(abs(a), axis=-1, keepdims=True) / 127
    step = np.where(step == 0, 1, step)
    units = a / step
    near = abs(units - np.floor(units) - 0.5) <= 0.05
    flips = np.rint(units) != np.clip(np.rint(b / step), -127, 127)
    return int(near.sum()), int((near & flips).sum()), int(flips.sum())


def tails():
    scales = np.array(json.loads(TAPS.read_text())["sample_tap_rms"], dtype=np.float32).ravel()
    rng = np.random.default_rng(SEED)
    x = (
        rng.standard_normal((len(scales) * 64, base.FF), dtype=np.float32)
        * scales.repeat(64)[:, None]
    )

    def silu(v):
        return v / (1 + np.exp(-np.clip(v, -80, 80)))

    ref = silu(x)
    approx = silu(quant(x))
    near, cross, flips = boundary(ref, approx)
    err = approx - ref
    rel = np.linalg.norm(err, axis=1) / np.linalg.norm(ref, axis=1)
    peak = abs(err).max(axis=1)
    return dict(
        source=str(TAPS.relative_to(ROOT)),
        sha256=base.sha256_file(TAPS),
        scales=scales.tolist(),
        tokens_per_scale=64,
        width=base.FF,
        method="Gaussian x at measured HC tap RMS; SiLU(Q8_0(x)) vs SiLU(x), absmax/127 per 32, nearest even, stored FP16 scale. Compare clipped INT8 codes on reference output grid; near = within 0.05 of half-integer.",
        rms_rel=rel.tolist(),
        max_abs_per_token=peak.tolist(),
        p99=float(np.percentile(rel, 99)),
        rms_rel_max=float(rel.max()),
        max_abs=float(peak.max()),
        near=near,
        cross=cross,
        conditional_cross_rate=cross / near,
        near_cross_rate=cross / x.size,
        flip_rate=flips / x.size,
    )


def replay():
    _, _, sources = base.frozen_windows(base.TRACE_ROOT)
    windows = {}
    for source in sources:
        t = base.load_shard(Path(source["directory"]), verify=True)
        for i in (0, 1):
            pre, dec = [t.ids[(t.win == i) & (t.phase == p)] for p in (0, 1)]
            if (
                len(pre) != 512
                or pre.min() < 0
                or pre.max() >= base.N_EXPERTS
                or (np.diff(np.sort(pre, axis=2)) == 0).any()
            ):
                raise ValueError("invalid prefill")
            windows[source["domain"] + str(i)] = (pre, dec)
        source.pop("train_sample")
        source.pop("heldout_sample")
    folds = {}
    prefill = {}
    for name, (pre, dec) in windows.items():
        train = np.concatenate(
            [np.concatenate(pair) for key, pair in windows.items() if key[-1] != name[-1]]
        )
        folds[name] = decode(train, dec)
        prefill[name] = fanout(train, pre, False)
        if name.startswith("code"):
            prefill["simulation" + name[-1]] = fanout(train, pre, True)
    totals = {k: sum(row[k] for row in folds.values()) for k in folds["code0"]}
    rates = {
        k: v / (128 * 6 * (39 if k.startswith("recall") else 40))
        for k, v in totals.items()
        if not k.startswith("loads")
    }
    return dict(
        sources=sources,
        fold_counts=folds,
        totals=totals,
        rates=rates,
        recall_denominator=29952,
        cache_denominator=30720,
        slots=base.SLOTS_PER_LAYER,
        gate=gate(rates["hits_24"], len(windows), False),
        hidden_recall=None,
        proxy_at_least_75=rates["hits_24"] >= 0.75,
    ), prefill


def report(r):
    a, p, q = r["decode"], r["prefill"], r["tails"]
    lines = [
        "# DS41F offline lookahead and prefill split",
        "",
        "**M2 unverified.** Only the M=16 and M=24 Markov cache proxies clear 75%. No recall score clears 75%. RT10R is 1017, like RT10. Four windows (two code, two prose), each 512 prefill + 32 decode. IDs and row metadata only. No router inputs, norms or logits. The staged 1214 dump is absent and its five nonadjacent HC means would lack paired router labels. No true LES or 200-window result.",
        "",
        "1214 shard 1 metadata confirms 40 layers, 384 experts, top 6, hidden 5120, FF 2304. No gate_inp tensors in shards 1–2. No model payload used.",
        "",
        "Train on both domains at the opposite window index, including prefill. Sum conditional next-layer expert frequencies over current IDs, with target marginals for unseen IDs. Score 29,952 adjacent-layer selections. Cache starts empty per window with 57 slots/layer. LFU breaks ties by age. Prefetch into LRU in reverse rank order before probing, assuming timely arrival. Layer 0 demand only. All 30,720 decode selections count.",
        "",
        f"LRU {a['rates']['hits_lru']:.4%}, LFU {a['rates']['hits_lfu']:.4%}.",
        "",
        "| M | Recall of six | Cache hit | Prefetch fills |",
        "|---:|---:|---:|---:|",
    ]
    for m in WIDTHS:
        lines.append(
            f"| {m} | {a['rates'][f'recall_{m}']:.4%} | {a['rates'][f'hits_{m}']:.4%} | {a['totals'][f'loads_{m}']} |"
        )
    lines += [
        "",
        "## Prefill service model",
        "",
        "Mean over 40 layers and four real prefix windows. Simulation uses two training folds, sampling eight without replacement from 256 most frequent experts (+0.5 smoothing). Hot set is the top 15% rounded down. Assume grouped weight reuse throughout. The group field separately tracks planner eligibility. Times are modeled µs per layer.",
        "",
        "FP32 gather reads and writes each route. Join reads routes and writes tokens. Add both to the maximum of CPU, GPU plus 5 µs launch and round trip, shared DDR and PCIe floors. One vector each way per token if GPU active. Legacy layer_us prices unique experts without batch scaling.",
        "",
        "| Tokens | Real unique | Real µs | Sim unique | Sim µs |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n in p["code0"]:
        means = [
            np.mean([v[n][key] for k, v in p.items() if k.startswith("simulation") == sim])
            for sim in (False, True)
            for key in ("unique", "split")
        ]
        lines.append(f"| {n} | " + " | ".join(f"{x:.2f}" for x in means) + " |")
    lines += [
        "",
        "## SiLU boundary stress",
        "",
        q["method"],
        "",
        f"2,560 synthetic tokens at 40 measured scales. Token RMS-relative p99 {q['p99']:.6%}, worst {q['rms_rel_max']:.6%}, max absolute {q['max_abs']:.6g}. Near-grid crossings {q['cross']}/{q['near']} ({q['conditional_cross_rate']:.4%} conditional, {q['near_cross_rate']:.4%} overall). All code flips {q['flip_rate']:.4%}.",
        "",
        "## Node 1 AVX-512 VNNI row benchmark",
        "",
        r["micro"]["protocol"],
        "",
        "Requested 7168 × 2048 proxy, both row directions. Synthetic packed weights. Direct expands per dot, reuse writes a decoded row once per call. N* is the first median win sustained through 64. Timing noise can move a crossing. No end-to-end inference claim.",
        "",
        "| Format, K, state | First win | N* |",
        "|---|---:|---:|---:|",
    ]
    for name, c in r["micro"]["cells"].items():
        lines.append(f"| {name} | {c['first_N']} | {c['sustained_N']} |")
    return "\n".join(lines) + "\n"


def main():
    a, p = replay()
    r = dict(
        task=TASK,
        clean_room_provenance={
            "author": "Codex-only",
            "MITNC-1.0_reuse": False,
            "basis": "Independent first principles, EPYC Zen 5 and repository replay/grouping contracts only",
        },
        seed=SEED,
        trace_model="DS41F-1017",
        target=base.geometry(),
        decode=a,
        prefill=p,
        pricing=base.asdict(base.PRICING),
        tails=tails(),
        micro=micro(),
    )
    payload = json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
    assert len(payload.encode()) < 500000
    OUT.mkdir(exist_ok=True)
    (OUT / (TASK + ".json")).write_text(payload)
    (OUT / "REPORT.md").write_text(report(r))


if __name__ == "__main__":
    main()
