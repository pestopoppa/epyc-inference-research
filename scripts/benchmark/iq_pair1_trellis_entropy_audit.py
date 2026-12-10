#!/usr/bin/env python3
"""CPU-only, bounded GGUF entropy probe and isolated Basalt PAIR1 screen.

Run under nice -n 19 taskset -c 20-23 env HIP_VISIBLE_DEVICES=-1.
No inference, model writes, GPU imports, production code changes, or throughput claims.
Entropy is the exact plug-in Shannon statistic of sampled symbols, not population
entropy or an achieved compressed rate. Scales stay raw in the code-only estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import time

import numpy as np

BASALT = Path("/mnt/raid0/llm/tmp/dive-20261210/repos/basalt")
SCRATCH = Path("/mnt/raid0/llm/tmp/dec10-ni")
MODELS = Path("/mnt/raid0/llm/models")
DEFAULT_MODELS = [
    MODELS / "Qwen3.8-27B-Q8_0.gguf",
    MODELS / "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
    MODELS / "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    MODELS / "unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
]
# GGML on-disk id -> (name, weights/block, bytes/block, qs offset).
FORMATS = {8: ("Q8_0", 32, 34, 2), 12: ("Q4_K", 256, 144, 16),
           23: ("IQ4_XS", 256, 136, 8), 14: ("Q6_K", 256, 210, 192), 30: ("BF16", 1, 2, 0)}
CLASSES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "output")
GATE_BPW = 1.5


def entropy(symbols):
    """Exact empirical H(X), bits/symbol; no binning, smoothing, or estimator correction."""
    _, counts = np.unique(np.asarray(symbols).ravel(), return_counts=True)
    if not counts.size:
        raise ValueError("empty symbol stream")
    prob = counts.astype(np.float64) / counts.sum()
    return float(-np.sum(prob * np.log2(prob)))


def code_stats(raw, qtype):
    name, weights, size, offset = FORMATS[qtype]
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, size)
    nominal = size * 8 / weights
    if name == "BF16":
        words = blocks.copy().view("<u2").ravel()
        codes = (words >> 7) & 255
        h = entropy(codes)
        h_bpw = 8 + h  # sign/mantissa byte is untouched
        metadata = 8.0
    elif name == "Q6_K":
        ql = blocks[:, :128].reshape(-1, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
        qh = blocks[:, 128:192].reshape(-1, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
        codes = (ql.reshape(-1, 8, 32) & 15) | ((qh.reshape(-1, 8, 32) & 3) << 4)
        h = entropy(codes)
        metadata = 18 * 8 / 256
        h_bpw = h + metadata
    else:
        qs = blocks[:, offset:]
        codes = qs.ravel() if name == "Q8_0" else np.concatenate((qs.ravel() & 15, qs.ravel() >> 4))
        h = entropy(codes)
        metadata = offset * 8 / weights
        h_bpw = h + metadata
    return {"quant": name, "sample_weights": len(blocks) * weights,
            "nominal_bpw": nominal, "H_symbol_bits": h, "H_bpw": h_bpw,
            "raw_metadata_bpw": metadata, "slack_bpw": nominal - h_bpw,
            "H_byte_bits": entropy(blocks),
            "byte_stream_slack_bpw": nominal * (1 - entropy(blocks) / 8),
            "gate": "GO" if nominal - h_bpw >= GATE_BPW else "DROP"}


def gguf_tensors(path):
    """Read-only GGUF v2/v3 table walker; skip tokenizer arrays, never map tensors as arrays."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = 0

        def take(fmt):
            nonlocal pos
            value = struct.unpack_from("<" + fmt, data, pos)
            pos += struct.calcsize("<" + fmt)
            return value[0] if len(value) == 1 else value

        def string():
            nonlocal pos
            n = take("Q")
            value = data[pos:pos+n]
            pos += n
            return value.decode("utf-8")

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(kind):
            nonlocal pos
            if kind in sizes:
                pos += sizes[kind]
            elif kind == 8:
                n = take("Q")
                pos += n
            elif kind == 9:
                elem, n = take("IQ")
                if elem in sizes:
                    pos += n * sizes[elem]
                else:
                    for _ in range(n):
                        skip(elem)
            else:
                raise ValueError(f"unknown metadata type {kind}")

        if data[:4] != b"GGUF":
            raise ValueError("not GGUF")
        pos = 4
        version, nt, nk = take("IQQ")
        if version not in (2, 3):
            raise ValueError("GGUF version")
        alignment = 32
        for _ in range(nk):
            key, kind = string(), take("I")
            if key == "general.alignment":
                if kind != 4:
                    raise ValueError("alignment must be uint32")
                alignment = take("I")
            else:
                skip(kind)
        tensors = []
        for _ in range(nt):
            name, nd = string(), take("I")
            shape = [take("Q") for _ in range(nd)]
            qtype, offset = take("IQ")
            tensors.append(dict(name=name, shape=shape, qtype=qtype, offset=offset))
        base = (pos + alignment - 1) // alignment * alignment
        for tensor in tensors:
            tensor["offset"] += base
        return tensors


def tensor_class(name):
    if ".indexer.q_proj." in name:
        return "indexer_q"
    if ".indexer.k_proj." in name:
        return "indexer_k"
    if name == "output.weight":
        return "output"
    for cls in CLASSES[:-1]:
        if f".{cls}." in name or f".{cls}_exps." in name or f".{cls}_shexp." in name:
            return cls
    if ".attn_qkv." in name:
        return "attn_qkv_fused"
    return None


def shards(path):
    if "-00001-of-" not in path.name:
        return [path]
    return sorted(path.parent.glob(path.name.replace("-00001-of-", "-?????-of-")))


def audit_entropy(paths, budget=20.0):
    start = time.monotonic()
    rows, coverage, files = [], [], []
    for path in paths:
        found = set()
        unsupported = set()
        for shard in shards(path):
            tensors = gguf_tensors(shard)
            stat = shard.stat()
            files.append(dict(path=str(shard), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                              tensor_table_sha256=hashlib.sha256(json.dumps(tensors, sort_keys=True).encode()).hexdigest()))
            with open(shard, "rb", buffering=0) as f:
                for tensor in tensors:
                    cls = tensor_class(tensor["name"])
                    qtype = tensor["qtype"]
                    if cls and qtype not in FORMATS:
                        unsupported.add((cls, qtype))
                    # One tensor per actual on-disk quant/class/model, never infer from filename.
                    key = (cls, qtype)
                    if cls is None or qtype not in FORMATS or key in found:
                        continue
                    if time.monotonic() - start > budget:
                        raise TimeoutError("entropy audit exceeded 20s; no successful receipt")
                    found.add(key)
                    _, weights, size, _ = FORMATS[qtype]
                    count = int(np.prod(tensor["shape"], dtype=np.int64)) // weights
                    n = min(count // 4, 256)
                    if n < 1:
                        continue
                    starts = [int(x) for x in np.linspace(0, count - n, 4)]
                    chunks = [os.pread(f.fileno(), n * size, tensor["offset"] + block * size) for block in starts]
                    raw = b"".join(chunks)
                    if len(raw) != 4 * n * size:
                        raise ValueError(f"truncated tensor in {shard}: {tensor['name']}")
                    row = code_stats(raw, qtype)
                    row.update(model=str(path), file=str(shard), tensor=tensor["name"],
                               tensor_class=cls, shape=tensor["shape"],
                               sample_block_starts=starts, blocks_per_slice=n,
                               sample_sha256=hashlib.sha256(raw).hexdigest())
                    rows.append(row)
        coverage.append({"model": str(path), "classes": sorted({c for c, _ in found}),
                         "unsupported_class_quant_ids": sorted(unsupported),
                         "missing_or_fused": sorted(set(CLASSES) - {c for c, _ in found})})
    elapsed = time.monotonic() - start
    if elapsed > budget:
        raise TimeoutError("entropy audit exceeded 20s")
    summary = {}
    for quant in sorted({r["quant"] for r in rows}):
        rr = [r for r in rows if r["quant"] == quant]
        # Weighted by sampled weights, not by entire checkpoint size.
        avg = sum(r["slack_bpw"] * r["sample_weights"] for r in rr) / sum(r["sample_weights"] for r in rr)
        summary[quant] = dict(sample_weighted_slack_bpw=avg,
                              min_slack_bpw=min(r["slack_bpw"] for r in rr),
                              max_slack_bpw=max(r["slack_bpw"] for r in rr),
                              gate="GO" if avg >= GATE_BPW else "DROP")
    per_class = []
    for quant, cls in sorted({(r["quant"], r["tensor_class"]) for r in rows}):
        rr = [r for r in rows if r["quant"] == quant and r["tensor_class"] == cls]
        total = sum(r["sample_weights"] for r in rr)
        avg = sum(r["slack_bpw"]*r["sample_weights"] for r in rr)/total
        per_class.append(dict(quant=quant, tensor_class=cls, sample_weights=total,
                              sample_weighted_slack_bpw=avg, gate="GO" if avg >= GATE_BPW else "DROP"))
    per_model = []
    for model, quant in sorted({(r["model"], r["quant"]) for r in rows}):
        rr = [r for r in rows if r["model"] == model and r["quant"] == quant]
        total = sum(r["sample_weights"] for r in rr)
        avg = sum(r["slack_bpw"]*r["sample_weights"] for r in rr)/total
        per_model.append(dict(model=model, quant=quant, sample_weighted_slack_bpw=avg,
                              gate="GO" if avg >= GATE_BPW else "DROP"))
    return dict(elapsed_seconds=elapsed, budget_seconds=budget, tensors=rows, files=files,
                by_quant_tensor_class=per_class, by_model_quant=per_model,
                coverage=coverage, by_quant=summary,
                MINE_gate="DROP" if summary["Q8_0"]["sample_weighted_slack_bpw"] < GATE_BPW else "GO",
                scope="sampled zero-order code entropy, raw scales; no tANS implementation after DROP",
                bf16="Real on-disk BF16 indexer q/k projections, exponent only; sign/mantissa byte retained. Not BF16 reconstructed from quantized weights.",
                selection="one tensor per model/actual-quant/class, first matching tensor in shard order; four deterministic equally spaced 256-block slices; not a whole-checkpoint or cross-model matched estimate",
                input_note="ThinkingCap IQ4_XS first shard was truncated and remaining shards absent; excluded in favor of complete unsloth UD-IQ4_XS shards. Mixed file label never treated as a uniform tensor quant.",
                estimand="zero-order pooled code symbols with raw metadata; byte stream is a separate alternative; no independence or achieved compression claim")


PROVENANCE_SCHEMA = {
    "base_weights": ("stock", "edited"),
    "precision_scope": ("whole_pack", "isolated_codec"),
    "drafting": ("none", "exact", "mode_biased"),
    "throughput_denominator": ("single_user", "aggregate"),
}


def validate_provenance(record, control=None):
    """Refuse missing axes and invalid isolated-effect/denominator attribution."""
    for field, choices in PROVENANCE_SCHEMA.items():
        if record.get(field) not in choices:
            raise ValueError(field)
    for field in ("base_revision", "artifact_sha256", "precision_manifest", "draft_policy"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(field)
    digest = record["artifact_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("artifact_sha256")
    users = record.get("concurrent_users")
    if type(users) is not int or users < 1:
        raise ValueError("concurrent_users")
    if record["throughput_denominator"] == "single_user" and users != 1:
        raise ValueError("single-user denominator requires one user")
    if control is not None:
        validate_provenance(control)
        for field in ("base_weights", "base_revision", "drafting", "draft_policy",
                      "throughput_denominator", "concurrent_users", "precision_scope"):
            if record[field] != control[field]:
                raise ValueError(f"unmatched control: {field}")
        if record["precision_scope"] == "isolated_codec":
            if record["precision_manifest"] != control["precision_manifest"]:
                raise ValueError("isolated codec requires matched non-codec precision manifest")
    return True


CPP = r'''
#include "src/kernels/cpu/stq_pair_avx512.cpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <ctime>
#include <sys/resource.h>
#include <vector>
#include "pair_rows.hpp"
namespace basalt::kernels::cpu {
const StqPair& stq_pair_row(int n) { return audit_rows[(n-24)/2]; }
}
using namespace basalt::kernels::cpu;
using namespace basalt::kernels::cpu::exl3_detail;
int main(int argc, char** argv) {
    if (argc != 2 || !__builtin_cpu_supports("avx512vnni")) return 2;
    std::string dir=argv[1];
    std::ofstream decoded(dir+"/decoded.bin",std::ios::binary);
    alignas(64) uint32_t cw[16];
    alignas(64) int16_t out[32];
    for (int n=24;n<=64;n+=2) {
        const auto& p=stq_pair_row(n);
        uint32_t m1=p.rot==19 ? (p.mask1>>16)|(p.mask1<<16) : p.mask1;
        for (int c=0;c<65536;c+=16) {
            for(int j=0;j<16;++j) cw[j]=c+j;
            auto v=decode16_int_i16_512(_mm512_load_si512(cw),_mm512_set1_epi32(p.mult),
                _mm512_set1_epi32(p.mask0&0x0fff0fff),_mm512_set1_epi32(m1&0x0fff0fff));
            _mm512_store_si512(out,v);
            decoded.write((char*)out,sizeof(out));
        }
    }
    decoded.close();
    std::mt19937 rng(20261210);
    auto acts=std::vector<Exl3Act>(8);
    const Exl3Act* ap[8]; float* op[8];
    std::vector<float> output(8*2304);
    for (int t=0;t<8;++t) {
        ap[t]=&acts[t]; op[t]=output.data()+t*2304;
        for(int i=0;i<5120;++i) acts[t].qi[i]=(int)(rng()%32769)-16384;
        for(int i=0;i<5120/128;++i) acts[t].d[i]=1.f/16384;
    }
    // Small matrix fixtures cover tail-biting, layout, and every rate against stq.py.
    std::ofstream fixtures(dir+"/fixtures.bin",std::ios::binary);
    for(int n=24;n<=64;n+=2) {
        std::vector<uint8_t> w(128*32*n/128);
        for(auto& b:w) b=rng()&255;
        fixtures.write((char*)w.data(),w.size());
        fixtures.write((char*)acts[0].qi,128*sizeof(int16_t));
        stq_rows_avx512(n,w.data(),128,ap,1,op,0,32);
        fixtures.write((char*)op[0],32*sizeof(float));
    }
    fixtures.close();
    // One prepared inner expert matrix, no Hadamard, activation quantization, or SwiGLU.
    for(int n=24;n<=64;n+=2) {
        size_t bytes=5120ULL*2304*n/128;
        std::vector<uint8_t> w(bytes);
        for(auto& b:w) b=rng()&255;
        for(int nt: {1,2,4,8}) {
            stq_rows_avx512(n,w.data(),5120,ap,nt,op,0,2304);
            std::vector<double> samples, cpu_samples;
            long involuntary=0;
            for(int rep=0;rep<5;++rep) {
                struct rusage before, after; timespec cpu_before, cpu_after;
                getrusage(RUSAGE_THREAD,&before);
                clock_gettime(CLOCK_THREAD_CPUTIME_ID,&cpu_before);
                auto start=std::chrono::steady_clock::now();
                stq_rows_avx512(n,w.data(),5120,ap,nt,op,0,2304);
                auto end=std::chrono::steady_clock::now();
                clock_gettime(CLOCK_THREAD_CPUTIME_ID,&cpu_after);
                getrusage(RUSAGE_THREAD,&after);
                cpu_samples.push_back((cpu_after.tv_sec-cpu_before.tv_sec)*1e6+(cpu_after.tv_nsec-cpu_before.tv_nsec)/1e3);
                involuntary+=after.ru_nivcsw-before.ru_nivcsw;
                samples.push_back(std::chrono::duration<double,std::micro>(end-start).count());
                // Observable output prevents dead-code elimination; outside timed window.
                double check=0; for(int j=0;j<nt*2304;++j) check+=output[j];
                if(!std::isfinite(check)) return 3;
            }
            std::cout<<n<<" "<<nt<<" "<<bytes;
            for(double us:samples) std::cout<<" "<<std::setprecision(17)<<us;
            for(double us:cpu_samples) std::cout<<" "<<std::setprecision(17)<<us;
            std::cout<<" "<<involuntary;
            std::cout<<"\n";
        }
    }
}
'''


def load_stq(root):
    spec = importlib.util.spec_from_file_location("audit_stq_reference", root / "tools/convert/stq.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_pair1(root, scratch):
    stq = load_stq(root)
    scratch.mkdir(parents=True, exist_ok=True)
    constants = ",\n".join("{%s}" % ",".join(str(v)+"u" for v in row) for row in stq.PAIR_ROWS)
    (scratch / "pair_rows.hpp").write_text("const basalt::kernels::cpu::StqPair audit_rows[21]={"+constants+"};\n")
    source = scratch / "screen.cpp"
    source.write_text("#include <iomanip>\n#include <cmath>\n" + CPP)
    binary = scratch / "pair1-screen"
    command = ["nice", "-n", "19", "taskset", "-c", "20-23", "g++", "-O3", "-march=native",
               "-std=c++17", "-I"+str(root), "-I"+str(root / "include"), str(source), "-o", str(binary)]
    subprocess.run(command, check=True, timeout=90)
    result = subprocess.run(["nice", "-n", "19", "taskset", "-c", "20-23", str(binary), str(scratch)],
                            check=True, capture_output=True, text=True, timeout=60)
    actual = np.fromfile(scratch / "decoded.bin", dtype="<i2").reshape(21, 65536, 2)
    parity = []
    for i, n in enumerate(range(24, 65, 2)):
        reference = stq.pair_decode(np.arange(65536, dtype=np.uint32), n)
        expected = reference.view("<f2").astype(np.float32)
        unrounded = actual[i].astype(np.float32) / 4096
        observed = unrounded.astype(np.float16).astype(np.float32)
        mismatches = int(np.count_nonzero(expected != observed))
        if mismatches:
            raise AssertionError(f"PAIR1 rate {n}: {mismatches} mismatches")
        parity.append(dict(n=n, bpw=n/16, codeword_pairs=65536, mismatches=mismatches,
                           comparison="AVX-512 int16 / 4096 rounded to FP16 versus stq.py FP16",
                           unrounded_component_differences=int(np.count_nonzero(expected != unrounded)),
                           max_unrounded_abs_error=float(np.max(np.abs(expected-unrounded))),
                           signed_zero_bit_differences=int(np.count_nonzero(observed.astype("<f2").view("<u2") != reference)),
                           reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest()))
    fixture_results = []
    with open(scratch / "fixtures.bin", "rb") as f:
        for n in range(24, 65, 2):
            tiles = np.frombuffer(f.read(32*n), dtype="<u2").reshape(1, 8, 2, n)
            # pair-major [OT/2][IT][2][n] -> [OT][IT][n], each tile [row, column].
            tiles = tiles.transpose(0, 2, 1, 3).reshape(-1, n)
            rounded_weights = stq.tile_weights(tiles, n).view("<f2").astype(np.float64)
            # Independent pre-round half-sum reference for the shipped integer GEMV.
            mult, rot, mask0, mask1 = stq.PAIR_ROWS[(n-24)//2]
            cw = stq.tile_codewords(tiles, n).astype(np.uint32)
            prod = cw * np.uint32(mult)
            rotated = (prod << np.uint32(rot)) | (prod >> np.uint32(32-rot))
            def unrounded_half_sum(h):
                lo = (h & 65535).astype("<u2").view("<f2").astype(np.float64)
                hi = (h >> 16).astype("<u2").view("<f2").astype(np.float64)
                return (lo + hi) * 4096
            pairs = np.stack((unrounded_half_sum(prod & mask0), unrounded_half_sum(rotated & mask1)), axis=-1)
            weights = np.empty_like(rounded_weights)
            weights[:, stq.tensor_core_perm()] = pairs.reshape(-1, 256)
            matrix = weights.reshape(2, 8, 16, 16).transpose(0, 3, 1, 2).reshape(32, 128)
            x = np.frombuffer(f.read(256), dtype="<i2").astype(np.float64) / 16384
            observed = np.frombuffer(f.read(128), dtype="<f4")
            expected = matrix @ x
            error = float(np.max(np.abs(expected - observed)))
            if not np.allclose(expected, observed, rtol=2e-5, atol=2e-5):
                raise AssertionError(f"row fixture n={n}: max error {error}")
            rounded_matrix = rounded_weights.reshape(2, 8, 16, 16).transpose(0, 3, 1, 2).reshape(32, 128)
            fixture_results.append(dict(n=n, max_abs_error_vs_unrounded_math=error,
                                        max_abs_error_vs_fp16_weights=float(np.max(np.abs(rounded_matrix @ x - observed)))))
    timings = []
    for line in result.stdout.splitlines():
        values = line.split()
        n, m, size = map(int, values[:3])
        samples = list(map(float, values[3:8]))
        cpu_samples = list(map(float, values[8:13]))
        involuntary = int(values[13])
        median = float(np.median(samples))
        vectors = 2 * (5120 + 2304)
        timings.append(dict(n=n, nominal_bpw=n/16, M=m, matrix_payload_bytes=size,
                            matrix_with_two_fp16_vectors_bytes=size+vectors,
                            matrix_packaged_bpw=(size+vectors)*8/(5120*2304),
                            full_three_matrix_expert_bytes=3*size+3*vectors,
                            us_samples=samples, us_per_call=median,
                            thread_cpu_us_samples=cpu_samples, median_thread_cpu_us=float(np.median(cpu_samples)),
                            involuntary_context_switches=involuntary,
                            effective_payload_GB_s=size/median/1000))
    return dict(codec="PAIR1", table="pair1-w16-v1", digest=stq.digest_of("pair1", 24, stq.PAIR_ROWS),
                exl3_mul1_mcg="distinct codebook, constants, rate IDs, and pair-major layout; never substituted",
                parity_pairs=21*65536, parity=parity, row_fixture_parity=fixture_results,
                fp16_numerical_parity="PASS: all pairs after FP16 conversion",
                fp16_bitwise_parity="FAIL: signed-zero signs are discarded by integer decode",
                raw_kernel_fp16_weight_parity="FAIL: integer kernel retains unrounded half-sums; matrix fixture documents the resulting output difference",
                microbench=timings, compile_command=command, binary=str(binary),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                scope="CANDIDATE bench observation: prepared inner expert matrix 5120x2304, warm cache, light-footprint 1 thread allowed on cores 20-23; scheduler interference recorded, not certified idle/light host load; not full-box, DRAM bandwidth, complete expert, or serving throughput",
                GB_s_definition="one packed matrix payload/call divided by wall time, decimal GB/s; no M multiplier; scales/prep excluded from timed row kernel",
                reps=5, warmups=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=Path)
    parser.add_argument("--basalt", type=Path, default=BASALT)
    parser.add_argument("--scratch", type=Path, default=SCRATCH / "iq-pair1-screen")
    parser.add_argument("--receipt", type=Path, default=Path("data/dec10-non-inference/IQ-PAIR1-TRELLIS-AND-ENTROPY-AUDIT-1.json"))
    args = parser.parse_args()
    if os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("requires HIP_VISIBLE_DEVICES=-1")
    if not set(os.sched_getaffinity(0)) <= {20, 21, 22, 23} or os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise RuntimeError("requires nice -n 19 taskset -c 20-23")
    if not args.scratch.resolve().is_relative_to(SCRATCH) or args.scratch.resolve().is_relative_to(Path.cwd()):
        raise ValueError("scratch binaries must stay outside the worktree under /mnt/raid0/llm/tmp/dec10-ni")
    receipt = dict(task="IQ-PAIR1-TRELLIS-AND-ENTROPY-AUDIT-1", category="CANDIDATE",
                   instrument_class="bench", status="running", date_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   predeclared=dict(entropy_gate_bpw=GATE_BPW, entropy_budget_seconds=20,
                                    parity_pairs=1376256, timing_reps=5,
                                    stop="stop after exact exhaustive parity and 84 bounded timing cells; no codec implementation after entropy DROP"),
                   host=dict(cpu=next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
                             affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
                             HIP_VISIBLE_DEVICES=os.environ["HIP_VISIBLE_DEVICES"], threads=1, loadavg_start=os.getloadavg()),
                   provenance_schema=PROVENANCE_SCHEMA,
                   provenance_rule="whole-pack precision comparisons cannot establish isolated codec quality; stock and edited bases, exact and mode-biased drafting, single-user and aggregate denominators are separate cells")
    receipt["entropy"] = audit_entropy(args.model or DEFAULT_MODELS)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2)+"\n")
    receipt["pair1"] = run_pair1(args.basalt, args.scratch)
    receipt["source_hashes"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [Path(__file__), args.basalt / "tools/convert/stq.py",
                                 args.basalt / "src/kernels/cpu/stq_pair_avx512.cpp"]}
    receipt["basalt_revision"] = subprocess.check_output(
        ["nice", "-n", "19", "taskset", "-c", "20-23", "git", "-C", str(args.basalt), "rev-parse", "HEAD"], text=True).strip()
    receipt["status"] = "complete"
    args.receipt.write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({"entropy": receipt["entropy"]["by_quant"], "parity_pairs": receipt["pair1"]["parity_pairs"],
                      "entropy_seconds": receipt["entropy"]["elapsed_seconds"], "receipt": str(args.receipt)}, indent=2))


if __name__ == "__main__":
    main()
