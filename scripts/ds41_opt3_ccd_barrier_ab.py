#!/usr/bin/env python3
"""OPT-3 A/B: GGML_CPU_CCD_BARRIER=0 (stock spin barrier) vs =1 (2-level per-CCD barrier).

Modes:
  --selftest   compile + run a standalone C11 stress test that mirrors ggml_barrier_ccd()
               (ggml-cpu.c) for n_threads in {17,20,24,33,48,96}; checks no thread ever passes
               a barrier before all peers arrived (round-counter invariant) and no deadlock.
  (default)    llama-bench A/B on 48 threads pinned to NUMA nodes 2+3 (cores 48-95).
  --dry-run    print the commands without running anything.
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

STRESS_C = r"""
#define _GNU_SOURCE
#include <stdatomic.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#define GRP 8
#define MAXG 64
struct grp { _Alignas(64) atomic_int count; _Alignas(64) atomic_int gen; };
static _Alignas(64) atomic_int root_count;
static _Alignas(64) atomic_int root_gen;
static struct grp G[MAXG];
static int N, ROUNDS;
static atomic_int *round_of;      /* per-thread completed-round counter */
static atomic_int errors;

/* verbatim logic of ggml_barrier_ccd() */
static void bar(int tid, int n) {
    int g = tid / GRP, ng = (n + GRP - 1) / GRP;
    int gs = n - g * GRP < GRP ? n - g * GRP : GRP;
    struct grp *p = &G[g];
    int gg = atomic_load_explicit(&p->gen, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&p->count, 1, memory_order_seq_cst) == gs - 1) {
        atomic_store_explicit(&p->count, 0, memory_order_relaxed);
        int rg = atomic_load_explicit(&root_gen, memory_order_relaxed);
        if (atomic_fetch_add_explicit(&root_count, 1, memory_order_seq_cst) == ng - 1) {
            atomic_store_explicit(&root_count, 0, memory_order_relaxed);
            atomic_fetch_add_explicit(&root_gen, 1, memory_order_seq_cst);
        } else {
            while (atomic_load_explicit(&root_gen, memory_order_relaxed) == rg) _mm_pause();
            atomic_thread_fence(memory_order_seq_cst);
        }
        atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
        return;
    }
    while (atomic_load_explicit(&p->gen, memory_order_relaxed) == gg) _mm_pause();
    atomic_thread_fence(memory_order_seq_cst);
}

static void *worker(void *arg) {
    int tid = (int)(long)arg;
    for (int r = 1; r <= ROUNDS; r++) {
        atomic_store_explicit(&round_of[tid], r, memory_order_relaxed);
        bar(tid, N);
        /* after barrier r every thread must have reached round r (and not beyond r+1) */
        for (int j = 0; j < N; j++) {
            int v = atomic_load_explicit(&round_of[j], memory_order_relaxed);
            if (v < r || v > r + 1) { atomic_fetch_add(&errors, 1); break; }
        }
        if ((r & 63) == 0) for (volatile int k = 0; k < (tid * 37) % 500; k++); /* skew */
        bar(tid, N);
    }
    return NULL;
}

int main(int argc, char **argv) {
    N = atoi(argv[1]); ROUNDS = atoi(argv[2]);
    round_of = calloc(N, sizeof(atomic_int));
    pthread_t th[512];
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (long i = 0; i < N; i++) pthread_create(&th[i], NULL, worker, (void *)i);
    for (int i = 0; i < N; i++) pthread_join(th[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double us = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e3 / (2.0 * ROUNDS);
    printf("{\"n\": %d, \"rounds\": %d, \"errors\": %d, \"us_per_barrier\": %.3f}\n", N, ROUNDS, errors, us);
    return errors != 0;
}
"""


def run(cmd, dry, env=None, timeout=None):
    print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return None
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def selftest(a):
    d = tempfile.mkdtemp(prefix="opt3_ccd_")
    src, exe = os.path.join(d, "stress.c"), os.path.join(d, "stress")
    open(src, "w").write(STRESS_C)
    r = run(["gcc", "-O2", "-std=gnu11", "-pthread", "-march=native", src, "-o", exe], a.dry_run)
    if r is not None and r.returncode:
        sys.exit(r.stderr)
    ok = True
    for n in a.selftest_threads:
        # oversubscription on the given cores is intentional: it also proves no-deadlock under preemption
        r = run(["taskset", "-c", a.selftest_cores, exe, str(n), str(a.rounds)], a.dry_run, timeout=600)
        if r is None:
            continue
        print(r.stdout.strip() or r.stderr.strip())
        ok &= r.returncode == 0
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def bench(a):
    results = {}
    for mode in a.modes:
        env = dict(os.environ, GGML_CPU_CCD_BARRIER=str(mode))
        cmd = ["numactl", f"--physcpubind={a.cores}", f"--membind={a.membind}",
               a.bench, "-m", a.model, "-t", str(a.threads), "-p", str(a.n_prompt),
               "-n", str(a.n_gen), "-r", str(a.reps), "-o", "json"] + a.extra
        tps = []
        for _ in range(a.trials):
            r = run(cmd, a.dry_run, env=env)
            if r is None:
                break
            if r.returncode:
                sys.exit(f"mode={mode} failed:\n{r.stderr[-2000:]}")
            for row in json.loads(r.stdout):
                tps.append((("pp" if row["n_prompt"] else "tg"), row["avg_ts"]))
        results[mode] = tps
    if a.dry_run:
        return 0
    summary = {}
    for mode, tps in results.items():
        for kind in ("pp", "tg"):
            v = [t for k, t in tps if k == kind]
            if v:
                summary[f"{kind}_ccd{mode}"] = {"median": statistics.median(v), "n": len(v)}
    for kind in ("pp", "tg"):
        b, c = summary.get(f"{kind}_ccd0"), summary.get(f"{kind}_ccd1")
        if b and c:
            summary[f"{kind}_delta_pct"] = 100.0 * (c["median"] / b["median"] - 1.0)
    out = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a), "summary": summary}, indent=2)
    print(out)
    if a.out:
        open(a.out, "w").write(out)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--selftest-threads", type=int, nargs="+", default=[17, 20, 24, 33, 48, 96])
    p.add_argument("--selftest-cores", default="0-31", help="keep off 32-47 (build) and 48-95 (bench)")
    p.add_argument("--rounds", type=int, default=20000)
    p.add_argument("--bench", default="/mnt/raid0/llm/llama-worktrees/cpu-v12-ccd-barrier-20261204/build/bin/llama-bench")
    p.add_argument("--model", default="")
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--cores", default="48-95", help="NUMA nodes 2+3 physical cores")
    p.add_argument("--membind", default="2,3")
    p.add_argument("--n-prompt", type=int, default=512)
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--trials", type=int, default=3, help="alternating-free trials per mode")
    p.add_argument("--modes", type=int, nargs="+", default=[0, 1])
    p.add_argument("--out", default="")
    p.add_argument("extra", nargs="*", help="extra llama-bench args after --")
    a = p.parse_args()
    if a.selftest:
        return selftest(a)
    if not a.model and not a.dry_run:
        p.error("--model is required for the A/B bench")
    return bench(a)


if __name__ == "__main__":
    sys.exit(main())
