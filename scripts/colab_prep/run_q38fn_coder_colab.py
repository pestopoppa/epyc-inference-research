"""Stage-1 Colab screen. Run with Python 3.11+ in a high-RAM Colab runtime.

Example: !python run_q38fn_coder_colab.py --work-dir /content/q38fn --gpu-layers 0
Budget at least 120 GB of free SSD and enough RAM for the unoffloaded core and
runtime buffers. For CUDA, choose --gpu-layers for the larger 54.8 GB core.
Requires git, cmake, a C++ compiler, and Python packages numpy, pyarrow and
wasmtime (normally only the latter needs installing: %pip install wasmtime==51.0.0).
Both GGUF shards are required; the shared n-gram shard is mmap/lazy on the host.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

TASK = "QUANT-RCO-PRIOR-AND-Q38FN-CODER-1"
RECEIPT = f"{TASK}.stage1_colab.json"
UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
UPSTREAM_REV = "0fd7adf8e96a15903f4d77e452b23c9eddfe1151"
CPYTHON_REV = "df793163d5821791d4e7caf88885a2c11a107986"
STDLIB = ("bisect", "copy", "difflib", "fractions", "graphlib", "heapq", "pathlib/__init__", "statistics")
WINDOW = 16
AA_CEILING = 1e-4
LIMITS = {"mean_kld_nats": 0.10, "coder_net_losses": 1, "general_net_losses": 3}
NGRAM_BYTES = 28_800_138_432
NGRAM_SHA = "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"
SAMPLE_SALT = f"{TASK}/stage1/v1"
ARMS = {
    "unpruned": {
        "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        "revision": "c3e6af47c7b11706ce9e81bf93044468c696c2aa",
        "rung": "IQ3_S", "experts": 512, "core_bytes": 54_817_524_224,
        "core_sha256": "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
    },
    "pruned": {
        "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
        "revision": "9f47b00b7e93105076cd26ec6bb67c5c2db96d04",
        "rung": "IQ1_M", "experts": 256, "core_bytes": 29_608_446_496,
        "core_sha256": "bfa3644db4adfff072fc946c20994f2909d2cf89879d83f80a4c811d4016c211",
    },
}
DATASETS = {
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                 "openai_humaneval/test-00000-of-00001.parquet", 30),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe",
             "all/test-00000-of-00001.parquet", 15),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              "main/test-00000-of-00001.parquet", 15),
}
WASI_URL = ("https://github.com/vmware-archive/webassembly-language-runtimes/releases/download/"
            "python/3.12.0%2B20231211-040d5a6/python-3.12.0-wasi-sdk-20.0.tar.gz")
WASI_SHA = "6c1cddbb69ae09e87eee2906bdc70539bff5f2969818a6f8457d4e6a6eb67d4d"
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}
GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hf_url(repo, revision, path, dataset=False):
    namespace = "datasets/" if dataset else ""
    return f"https://huggingface.co/{namespace}{repo}/resolve/{revision}/{path}"


def download(url, dest, digest=None, size=None):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".partial")
        try:
            if (size is None or size >= 10_000_000) and shutil.which("aria2c") and url.startswith("http"):
                subprocess.run([
                    "aria2c", "-x", "16", "-s", "16", "-k", "16M", "--max-tries=5",
                    "--retry-wait=3", "--allow-overwrite=true", "--auto-file-renaming=false",
                    "--summary-interval=30", "--console-log-level=warn",
                    "-d", str(partial.parent), "-o", partial.name, url,
                ], check=True)
            else:
                with urllib.request.urlopen(url, timeout=180) as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target, 8 << 20)
            require(size is None or partial.stat().st_size == size, f"Size mismatch for {url}")
            require(digest is None or sha256(partial) == digest, f"SHA-256 mismatch for {url}")
            partial.replace(dest)
        finally:
            partial.unlink(missing_ok=True)
    else:
        require(size is None or dest.stat().st_size == size, f"Size mismatch for {dest}")
        require(digest is None or sha256(dest) == digest, f"SHA-256 mismatch for {dest}")
    return dest


def shard_name(rung, index):
    return f"{rung}/Qwen3.8-Flash-Next-GSQ-RCO-{rung}-{index:05d}-of-00002.gguf"


def model_files(work):
    shared = work / "shared-ngram.gguf"
    models = {}
    manifest = {}
    for arm, spec in ARMS.items():
        core, host = (shard_name(spec["rung"], i) for i in (1, 2))
        core_url, host_url = (hf_url(spec["repo"], spec["revision"], name) for name in (core, host))
        print(f"Verifying {arm} shards", flush=True)
        core_path = download(core_url, work / arm / core, spec["core_sha256"], spec["core_bytes"])
        if not shared.exists() or not models:
            download(host_url, shared, NGRAM_SHA, NGRAM_BYTES)
        host_path = work / arm / host
        if not host_path.exists():
            os.link(shared, host_path)
        require(host_path.samefile(shared), f"{host_path} must link to the verified shared shard")
        models[arm] = core_path
        manifest[arm] = {
            **spec, "core_file": core, "host_file": host, "host_bytes": NGRAM_BYTES,
            "host_sha256": NGRAM_SHA, "total_bytes": spec["core_bytes"] + NGRAM_BYTES,
            "core_url": core_url, "host_url": host_url,
            **inspect_model(core_path, host_path, spec["experts"]),
        }
    require(manifest["unpruned"]["tokenizer_sha256"] == manifest["pruned"]["tokenizer_sha256"],
            "Tokenizer metadata differs between arms")
    return models, manifest


def gguf_header(path):
    """Read v3 little-endian metadata and descriptors without loading tensor data."""
    with path.open("rb") as stream:
        def read(n):
            data = stream.read(n)
            require(len(data) == n, "Truncated GGUF header")
            return data

        def unpack(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))

        def string():
            length, = unpack("Q")
            require(length <= 128 << 20, "Oversized GGUF string")
            return read(length)

        def metadata_value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                item_kind, count = unpack("IQ")
                require(count <= 10_000_000, "Oversized GGUF metadata array")
                if item_kind == 8:
                    for _ in range(count):
                        string()
                else:
                    require(item_kind in GGUF_SCALARS, "Unknown GGUF array type")
                    read(count * struct.calcsize("<" + GGUF_SCALARS[item_kind]))
                return None
            require(kind in GGUF_SCALARS, "Unknown GGUF metadata type")
            return unpack(GGUF_SCALARS[kind])[0]

        require(read(4) == b"GGUF" and unpack("I") == (3,), "Expected GGUF v3 LE")
        tensor_count, metadata_count = unpack("QQ")
        require(max(tensor_count, metadata_count) <= 100_000, "Oversized GGUF header")
        metadata, fingerprints = {}, {}
        for _ in range(metadata_count):
            key = string().decode()
            require(key not in metadata, f"Duplicate GGUF metadata key {key}")
            start = stream.tell()
            kind, = unpack("I")
            metadata[key] = metadata_value(kind)
            if key.startswith("tokenizer.ggml."):
                end = stream.tell()
                stream.seek(start)
                fingerprints[key] = hashlib.sha256(read(end - start)).hexdigest()
        tensors = {}
        for _ in range(tensor_count):
            name = string().decode()
            rank, = unpack("I")
            require(1 <= rank <= 4 and name not in tensors, f"Invalid descriptor for {name}")
            dims = unpack("Q" * rank)
            ggml_type, _offset = unpack("IQ")
            tensors[name] = (dims, GGML_TYPES.get(ggml_type, f"GGML_TYPE_{ggml_type}"))
        tokenizer = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
        return metadata, tensors, tokenizer


def inspect_model(core_path, host_path, experts):
    core, tensors, tokenizer = gguf_header(core_path)
    host, host_tensors, _ = gguf_header(host_path)
    arch = core["general.architecture"].decode()
    require(arch == "qwen4exp", f"Unexpected architecture {arch}")
    require(core[f"{arch}.expert_count"] == experts and core[f"{arch}.expert_used_count"] == 10,
            "Unexpected routed or active expert count")
    require(core[f"{arch}.block_count"] == 48, "Unexpected block count")
    require(core["split.no"] == 0 and host["split.no"] == 1
            and core["split.count"] == host["split.count"] == 2, "Unexpected split metadata")
    require(host_tensors.keys() == {"per_layer_token_embd.weight"}
            and host_tensors["per_layer_token_embd.weight"][1] == "IQ4_NL"
            and not host_tensors.keys() & tensors.keys(), "Unexpected n-gram tensor allocation")

    per_layer = {}
    for name, (dims, kind) in tensors.items():
        match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight", name)
        if match:
            require(len(dims) == 3 and dims[-1] == experts, f"Wrong expert dimension in {name}")
            per_layer.setdefault(int(match[1]), {})[match[2]] = kind
    require(set(per_layer) == set(range(48)), "Incomplete routed expert layer coverage")
    for layer, projections in per_layer.items():
        require(projections.keys() in ({"gate", "up", "down"}, {"gate_up", "down"}),
                f"Incomplete expert projections in block {layer}")
    require(core["split.tensors.count"] == len(tensors) + len(host_tensors), "Split tensor count mismatch")
    return {
        "architecture": arch, "tokenizer_sha256": tokenizer, "active_experts": 10,
        "core_type_counts": dict(collections.Counter(kind for _, kind in tensors.values())),
        "host_type_counts": {"IQ4_NL": 1}, "host_tensor_shape": host_tensors["per_layer_token_embd.weight"][0],
        "expert_types_by_layer": per_layer,
    }


# A standalone client of the upstream C API. Each file is an independent
# teacher-forced sequence. Output is token IDs followed by raw float32 logits.
PROBE = r"""
#include "llama.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

template<class T>
void write(std::ofstream & out, const T * data, size_t count) {
    out.write(reinterpret_cast<const char *>(data), count * sizeof(T));
}

int main(int argc, char ** argv) {
    if (argc < 7) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::atoi(argv[1]);
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    const llama_model_tensor_buft_override overrides[] = {
        {"^per_layer_token_embd[.]weight$", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}
    };
    mp.tensor_buft_overrides = overrides;
    auto * model = llama_model_load_from_file(argv[4], mp);
    if (!model) return 2;
    const auto * vocab = llama_model_get_vocab(model);
    const int32_t nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = std::atoi(argv[2]);
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    auto batch = llama_batch_init(512, 0, 1);
    const int window = std::atoi(argv[3]);

    for (int i = 6; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        if (!in) return 4;
        const std::string content((std::istreambuf_iterator<char>(in)), {});
        std::vector<llama_token> ids(content.size() + 16);
        const int n = llama_tokenize(vocab, content.data(), content.size(), ids.data(),
                                     ids.size(), true, false);
        if (window < 1 || n < window + 1 || window >= 256) return 5;
        const int start = std::min(n - window - 1, 64);
        const int32_t length = start + window + 1;
        const std::string destination = std::string(argv[5]) + "/" + std::to_string(i-6) + ".bin";
        std::ofstream out(destination, std::ios::binary);
        write(out, &nv, 1);
        write(out, &length, 1);
        write(out, ids.data(), length);

        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = length - 1;
        for (int j = 0; j < batch.n_tokens; ++j) {
            batch.token[j] = ids[j];
            batch.pos[j] = j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = j >= start;
        }
        if (llama_decode(ctx, batch) != 0) return 6;
        for (int j = start; j < batch.n_tokens; ++j) {
            const float * logits = llama_get_logits_ith(ctx, j);
            if (!logits) return 7;
            write(out, logits, nv);
        }
        out.close();
        if (!out) return 8;
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
"""


def build_backend(work, gpu_layers, jobs):
    # A fresh checkout and build directory prevent reuse of local patches or binaries.
    source = work / "llama.cpp"
    subprocess.run(["git", "init", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "fetch", "--depth=1", UPSTREAM, UPSTREAM_REV], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    require(actual == UPSTREAM_REV, "Unexpected llama.cpp revision")
    status = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    require(not status, "Expected a clean upstream checkout")

    build = work / "build"
    cm_cmd = ["cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
              "-DBUILD_SHARED_LIBS=ON", "-DGGML_NATIVE=OFF", "-DGGML_BLAS=OFF",
              f"-DGGML_CUDA={'ON' if gpu_layers else 'OFF'}",
              "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_CURL=OFF"]
    if shutil.which("ninja"):
        cm_cmd.append("-GNinja")
    if gpu_layers:
        cm_cmd.append("-DCMAKE_CUDA_ARCHITECTURES=native")
    subprocess.run(cm_cmd, check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-server", "-j", str(jobs)], check=True)
    probe_source = work / "probe.cpp"
    probe_source.write_text(PROBE)
    binary_dir = build / "bin"
    probe = binary_dir / "stage1-logits"
    subprocess.run(["c++", "-std=c++17", "-O2", str(probe_source), "-I", str(source / "include"),
                    "-I", str(source / "ggml/include"), "-L", str(binary_dir),
                    "-Wl,-rpath,$ORIGIN", "-lllama", "-lggml-base",
                    "-o", str(probe)], check=True)
    return probe, binary_dir / "llama-server"


def corpus_files(work):
    manifest = {}
    for name in STDLIB:
        url = f"https://raw.githubusercontent.com/python/cpython/{CPYTHON_REV}/Lib/{name}.py"
        path = download(url, work / "stdlib" / (name + ".py"))
        manifest[name] = {"url": url, "sha256": sha256(path), "path": str(path)}
    return manifest


def load_logits(path):
    import numpy as np

    with path.open("rb") as stream:
        vocab, length = struct.unpack("<ii", stream.read(8))
        require(0 < vocab <= 1_000_000 and WINDOW < length <= 512, "Invalid probe dimensions")
        ids = np.fromfile(stream, "<i4", length)
        logits = np.fromfile(stream, "<f4")
    require(ids.size == length and (ids >= 0).all() and (ids < vocab).all(), "Invalid token IDs")
    require(logits.size == WINDOW * vocab and np.isfinite(logits).all(), "Incomplete or nonfinite logits")
    return ids, logits.reshape(WINDOW, vocab)


def kld_rows(a, b):
    import numpy as np

    require(a.shape == b.shape, "Logit dimensions differ")

    def log_softmax(logits):
        z = logits.astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    p, q = log_softmax(a), log_softmax(b)
    return np.maximum(0, np.sum(np.exp(p) * (p - q), axis=1))


def aa_pass(max_kld, bit_exact):
    return math.isfinite(max_kld) and 0 <= max_kld <= AA_CEILING and max_kld == 0 and bit_exact


def distribution_screen(probe, models, corpus, run_dir, args, evidence):
    import numpy as np

    order = ("unpruned", "pruned", "unpruned", "pruned")
    for i, arm in enumerate(order):
        output = run_dir / f"logits-{i}"
        output.mkdir()
        with (run_dir / f"logits-{i}.log").open("w") as log:
            subprocess.run([str(probe), str(args.gpu_layers), str(args.threads), str(WINDOW),
                            str(models[arm]), str(output), *(v["path"] for v in corpus.values())],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
    evidence.update({"reload_order": order, "aa_ceiling_nats": AA_CEILING, "aa": {}})
    checks = {arm: {"max_kld": 0.0, "bit_exact": True} for arm in ARMS}
    for i in range(len(corpus)):
        pairs = [load_logits(run_dir / f"logits-{run}" / f"{i}.bin") for run in range(4)]
        require(all(np.array_equal(ids, pairs[0][0]) for ids, _ in pairs), "Token alignment differs")
        for arm, first, second in ((order[0], 0, 2), (order[1], 1, 3)):
            a, b = pairs[first][1], pairs[second][1]
            row = checks[arm]
            row["max_kld"] = max(row["max_kld"], float(kld_rows(a, b).max()),
                                 float(kld_rows(b, a).max()))
            row["bit_exact"] &= np.array_equal(a.view("u4"), b.view("u4"))
    evidence["aa"] = checks
    require(all(aa_pass(row["max_kld"], row["bit_exact"]) for row in checks.values()),
            "A/A failed: require finite zero KLD and bit-identical raw logits on both arms")
    per_document = {}
    for i, name in enumerate(corpus):
        logits = [load_logits(run_dir / f"logits-{run}" / f"{i}.bin")[1] for run in range(4)]
        per_document[name] = [kld_rows(logits[j], logits[j + 1]).tolist() for j in (0, 2)]
    evidence.update({
        "direction": "KL(unpruned || pruned)", "unit": "nats", "full_vocab": True,
        "context": 512, "batch": 512, "positions_per_document": WINDOW,
        "unique_positions": len(corpus) * WINDOW, "repeats_per_position": 2,
        "mean_kld": float(np.mean(list(per_document.values()))), "per_document": per_document,
    })


def load_tasks(work):
    import pyarrow.parquet as pq

    tasks, manifest = [], {}
    for suite, (repo, revision, filename, count) in DATASETS.items():
        url = hf_url(repo, revision, filename, dataset=True)
        path = download(url, work / "datasets" / f"{suite}.parquet")
        rows = pq.read_table(path).to_pylist()
        ranked = sorted(enumerate(rows), key=lambda item: hashlib.sha256(
            f"{SAMPLE_SALT}/{suite}/{item[0]}".encode()).digest())
        require(len(ranked) >= count, f"Insufficient {suite} test rows")
        selected = ranked[:count]
        manifest[suite] = {"url": url, "sha256": sha256(path), "rows": [i for i, _ in selected]}
        tasks.extend((suite, i, row) for i, row in selected)
    return tasks, manifest


def generation(suite, row):
    if suite == "humaneval":
        return row["prompt"], 512, ["\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint("]
    if suite == "mmlu":
        choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        return f"{row['question']}\n{choices}\nAnswer with one letter (A, B, C, or D).\nAnswer:", 16, ["\n"]
    return (f"{row['question']}\nSolve the problem and end with a line of the form #### number.\nSolution:",
            512, [])


def numeric_answer(text):
    from decimal import Decimal

    matches = re.findall(r"^\s*####[ \t]*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$", text, re.MULTILINE)
    return Decimal(matches[-1].replace(",", "")) if matches else None


class HumanEval:
    """Run generated code in a fuel- and memory-limited WASI instance."""

    def __init__(self, work):
        import wasmtime as wasm

        self.wasm = wasm
        self.runtime = work / "wasi-python"
        self.runtime.mkdir(exist_ok=True)
        bundle = download(WASI_URL, work / "wasi-python.tar.gz", WASI_SHA)
        names = ("bin/python-3.12.0.wasm", "usr/local/lib/python312.zip",
                 "usr/local/lib/python3.12/os.py", "usr/local/lib/python3.12/lib-dynload/.empty")
        with tarfile.open(bundle) as archive:
            for name in names:
                target = self.runtime / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(name) as source, target.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
        config = wasm.Config()
        config.consume_fuel = True
        self.engine = wasm.Engine(config)
        self.module = wasm.Module.from_file(self.engine, str(self.runtime / names[0]))
        self.linker = wasm.Linker(self.engine)
        self.linker.define_wasi()

    def check(self, row, completion):
        wasm = self.wasm
        entry = row["entry_point"]
        require(entry.isidentifier(), "Invalid HumanEval entry point")
        solution = row["prompt"] + completion
        script = (
            "import sys\n"
            "_exit = sys.exit\n"
            "sys.argv[:] = ['humaneval']\n"
            "scope = {'__name__': '__humaneval__'}\n"
            "try:\n"
            f"    exec(compile({solution!r}, '<candidate>', 'exec'), scope)\n"
            f"    exec(compile({row['test']!r}, '<tests>', 'exec'), scope)\n"
            f"    scope['check'](scope[{entry!r}])\n"
            "except BaseException:\n"
            "    _exit(1)\n"
            "_exit(73)\n"
        )
        config = wasm.WasiConfig()
        config.argv = ["/usr/local/bin/python", "-I", "-B", "-c", script]
        config.preopen_dir(str(self.runtime / "usr"), "/usr", fs_mutable=False)
        store = wasm.Store(self.engine)
        store.set_limits(memory_size=128 << 20)
        store.set_fuel(12_000_000_000)
        store.set_wasi(config)
        instance = self.linker.instantiate(store, self.module)
        try:
            instance.exports(store)["_start"](store)
        except wasm.ExitTrap as exc:
            return exc.code == 73
        except wasm.Trap:
            return False
        return False



def score(suite, row, content, oracle):
    if suite == "humaneval":
        return oracle.check(row, content)
    if suite == "mmlu":
        match = re.fullmatch(r"\s*([ABCD])[.)]?\s*", content, re.IGNORECASE)
        return bool(match and "ABCD".index(match[1].upper()) == row["answer"])
    expected = numeric_answer(row["answer"])
    require(expected is not None, "Missing GSM8K reference answer")
    return numeric_answer(content) == expected


def request(base, endpoint, payload=None, timeout=600):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + endpoint, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


@contextlib.contextmanager
def serve(binary, model, args, log_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
               "-ngl", str(args.gpu_layers), "-t", str(args.threads), "-tb", str(args.threads),
               "-c", "2048", "-b", "512", "-ub", "512", "-np", "1",
               "--load-mode", "mmap", "--lazy-mode", "on", "--no-cache-prompt",
               "--no-context-shift", "--fit", "off", "-ot", "^per_layer_token_embd[.]weight$=CPU"]
    env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    base = f"http://127.0.0.1:{port}"
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                require(proc.poll() is None, f"llama-server exited; see {log_path}")
                try:
                    if request(base, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"llama-server did not load; see {log_path}")
            yield base
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def task_screen(binary, models, tasks, oracle, run_dir, args, evidence):
    keyed = [(suite, i, row, {"suite": suite, "row": i, "task_id": row.get("task_id")})
             for suite, i, row in tasks]
    evidence["items"] = [result for _, _, _, result in keyed]
    # Alternate arm order by block with an even split within each dataset.
    blocks = [[item for j, item in enumerate(keyed) if j % 2 == block] for block in (0, 1)]
    for block, items in enumerate(blocks):
        order = list(models) if block == 0 else list(reversed(models))
        for arm in order:
            print(f"Scoring block {block + 1} with {arm}", flush=True)
            with serve(binary, models[arm], args, run_dir / f"server-{block}-{arm}.log") as base:
                for suite, _, row, result in items:
                    prompt, budget, stops = generation(suite, row)
                    response = request(base, "/completion", {
                        "prompt": prompt, "n_predict": budget, "temperature": 0.0, "seed": 0,
                        "cache_prompt": False, "stop": stops, "stream": False,
                    }, timeout=args.timeout)
                    content = response["content"]
                    stop = response["stop_type"]
                    require(response["truncated"] is False and stop in {"eos", "word", "limit"},
                            f"Invalid or truncated prompt for {suite} row {result['row']}")
                    result[arm] = {"passed": score(suite, row, content, oracle), "stop_type": stop,
                                   "tokens_predicted": response["tokens_predicted"], "output": content}


def summarize(items, suites, expected_n):
    rows = [item for item in items if item["suite"] in suites]
    require(len(rows) == expected_n and len({(row["suite"], row["row"]) for row in rows}) == expected_n,
            f"Incomplete paired suite {suites}")
    pairs = [(row["unpruned"]["passed"], row["pruned"]["passed"]) for row in rows]
    lost = sum(a and not b for a, b in pairs)
    gained = sum(b and not a for a, b in pairs)
    return {
        "n": len(pairs), "unpruned_passed": sum(a for a, _ in pairs),
        "pruned_passed": sum(b for _, b in pairs), "lost": lost, "gained": gained,
        "net_losses": lost - gained, "accuracy_delta": (gained - lost) / len(pairs),
    }


def decision(kld, coder, general):
    reasons = []
    if not math.isfinite(kld) or not 0 <= kld <= LIMITS["mean_kld_nats"]:
        reasons.append("mean full-vocabulary KLD exceeds the Stage-1 limit or is invalid")
    if coder["net_losses"] > LIMITS["coder_net_losses"]:
        reasons.append("HumanEval net losses exceed the Stage-1 limit")
    if general["net_losses"] > LIMITS["general_net_losses"]:
        reasons.append("general-task net losses exceed the Stage-1 limit")
    return ("DROP" if reasons else "GO"), reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, default=Path("q38fn-stage1"))
    parser.add_argument("--gpu-layers", type=int, default=0, help="Positive values build clean upstream CUDA")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--timeout", type=int, default=7200, help="Seconds per load, probe or request")
    args = parser.parse_args()
    require(args.gpu_layers >= 0 and min(args.threads, args.jobs, args.timeout) > 0, "Invalid runtime options")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    run_dir = work / time.strftime("run-%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir.mkdir()
    report = {
        "task_id": TASK, "stage": 1, "verdict": "DROP", "status": "incomplete",
        "thresholds": LIMITS, "run_directory": str(run_dir),
        "comparison": "Matched nominal 3.5 transformer bpw; compares released artifacts with distinct allocations.",
        "host_shard_policy": "Required GGUF split, shared on disk, CPU tensor override and lazy mmap",
        "backend": {"upstream": UPSTREAM, "revision": UPSTREAM_REV, "threads": args.threads,
                    "gpu_layers": args.gpu_layers, "build": "CUDA" if args.gpu_layers else "CPU"},
        "selection_salt": SAMPLE_SALT, "inference": {"temperature": 0.0, "seed": 0, "context": 2048},
    }
    try:
        # Validate dependencies, benchmark input and the sandbox before downloading model weights.
        tasks, report["datasets"] = load_tasks(work)
        oracle = HumanEval(work)
        for suite, _, row in tasks:
            if suite == "humaneval":
                require(oracle.check(row, row["canonical_solution"]), f"Oracle failed on {row['task_id']}")
                require(not oracle.check(row, "\n    raise AssertionError\n"),
                        f"Oracle accepted a failing control on {row['task_id']}")
        models, report["models"] = model_files(work)
        corpus = corpus_files(work)
        report["stdlib_holdout"] = {name: {k: v for k, v in data.items() if k != "path"}
                                    for name, data in corpus.items()}
        probe, server = build_backend(run_dir, args.gpu_layers, args.jobs)
        report["backend"]["server_sha256"] = sha256(server)
        report["backend"]["probe_sha256"] = sha256(probe)
        report["distribution"] = {}
        distribution_screen(probe, models, corpus, run_dir, args, report["distribution"])
        report["generation"] = {}
        task_screen(server, models, tasks, oracle, run_dir, args, report["generation"])
        items = report["generation"]["items"]
        coder = summarize(items, {"humaneval"}, 30)
        general = summarize(items, {"mmlu", "gsm8k"}, 30)
        report["scores"] = {"coder": coder, "general": general, "mmlu": summarize(items, {"mmlu"}, 15),
                            "gsm8k": summarize(items, {"gsm8k"}, 15)}
        report["verdict"], report["reasons"] = decision(report["distribution"]["mean_kld"], coder, general)
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - record incomplete runs
        report["reasons"] = [f"{type(exc).__name__}: {exc}"]
        print(report["reasons"][0], file=sys.stderr)
    finally:
        temporary = run_dir / RECEIPT
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(work / RECEIPT)
        print(f"{report['verdict']} ({report['status']}) {work / RECEIPT}", flush=True)
    return 0 if report["verdict"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
