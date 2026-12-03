#!/usr/bin/env python3
"""Observation-only H=7168 RMS norm locality probe; run on CPUs 24-39 only."""

import json
import os
import pathlib
import statistics
import subprocess
import tempfile
from datetime import datetime, timezone

C_SOURCE = r"""
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#define H 7168
#define N 2000
static float *x, *y;
static atomic_int state;
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c,&s); if(sched_setaffinity(0,sizeof(s),&s)) {perror("affinity"); exit(2);} }
static void *producer(void *p) {
    pin(*(int *)p);
    for(int k=0;k<N;k++) {
        while(atomic_load_explicit(&state,memory_order_acquire)!=1) _mm_pause();
        for(int i=0;i<H;i++) x[i] += 0.000001f;
        atomic_store_explicit(&state,2,memory_order_release);
    }
    return NULL;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW,&t); return t.tv_sec*1e6+t.tv_nsec/1000.; }
static void norm(void) {
    double s=0; for(int i=0;i<H;i++) s+=(double)x[i]*x[i];
    float a=1.f/sqrtf((float)(s/H)+1e-5f);
    for(int i=0;i<H;i++) y[i]=x[i]*a;
    asm volatile("" : : "r"(y) : "memory");
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    pin(24);
    x=mmap(NULL,H*sizeof(float),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    y=aligned_alloc(64,H*sizeof(float)); if(x==MAP_FAILED||!y) return 2;
    for(int i=0;i<H;i++) { x[i]=1.f+(i%17)*.01f; y[i]=0; }
    FILE *f=fopen("/proc/self/numa_maps","r"); char *line=NULL; size_t len=0; unsigned long addr;
    while(getline(&line,&len,f)>0) if(sscanf(line,"%lx",&addr)==1 && addr==(unsigned long)x) { fprintf(stderr,"%s",line); break; }
    free(line); fclose(f);
    int producer_cpu = !strcmp(argv[1],"cross") ? 32 : 31;
    int handoff = !strcmp(argv[1],"bounce") || !strcmp(argv[1],"cross");
    pthread_t t; if(handoff && pthread_create(&t,NULL,producer,&producer_cpu)) return 2;
    norm();
    for(int k=0;k<N;k++) {
        if(handoff) { atomic_store_explicit(&state,1,memory_order_release); while(atomic_load_explicit(&state,memory_order_acquire)!=2) _mm_pause(); }
        if(!strcmp(argv[1],"cold")) { for(int i=0;i<H;i+=16) _mm_clflush(x+i); _mm_mfence(); }
        double start=now(); norm(); double end=now(); printf("%.4f\n",end-start);
        if(handoff) atomic_store_explicit(&state,0,memory_order_release);
    }
    if(handoff) pthread_join(t,NULL);
    fprintf(stderr,"checksum=%g\n",y[0]); munmap(x,H*sizeof(float)); free(y); return 0;
}
"""


def main():
    if not os.sched_getaffinity(0) <= set(range(24, 40)):
        raise SystemExit("Run pinned to CPUs 24-39 only")
    results = {}
    with tempfile.TemporaryDirectory(prefix="ds41-w27-") as temp:
        source = pathlib.Path(temp) / "hcnorm_probe.c"
        binary = pathlib.Path(temp) / "hcnorm_probe"
        source.write_text(C_SOURCE)
        subprocess.run(
            ["gcc-15", "-O3", "-march=native", "-pthread", str(source), "-lm", "-o", str(binary)],
            check=True,
        )
        for name, node, mode in (
            ("local_hot", 1, "hot"),
            ("same_ccd_handoff", 1, "bounce"),
            ("cross_ccd_handoff", 1, "cross"),
            ("local_cold", 1, "cold"),
            ("remote_cold", 3, "cold"),
        ):
            proc = subprocess.run(
                ["numactl", f"--membind={node}", str(binary), mode],
                text=True, capture_output=True, check=False,
            )
            if proc.returncode:
                results[name] = {"error": proc.stderr.strip(), "returncode": proc.returncode}
                continue
            values = sorted(float(v) for v in proc.stdout.splitlines())
            if len(values) != 2000:
                raise RuntimeError(f"{name}: expected 2000 samples, got {len(values)}")
            results[name] = {
                "median_us": statistics.median(values),
                "p95_us": values[1899],
                "iterations": len(values),
                "input_numa_maps": proc.stderr.splitlines()[0],
            }
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "results": results}, indent=2))


if __name__ == "__main__":
    main()
