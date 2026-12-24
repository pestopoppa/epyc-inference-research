#!/usr/bin/env python3
"""Run Batch 1B on Colab with a pinned source tarball and a Batch 1A reference receipt."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import tarfile
from itertools import pairwise
from pathlib import Path

N_CTX, N_CHUNK, N_VOCAB = 512, 32, 248320
N_TOKENS = N_CTX * N_CHUNK
N_SCORED = N_CHUNK * (N_CTX // 2 - 1)
TOKEN_STRUCT = struct.Struct(f"<{N_TOKENS}i")
LOGITS_BYTES = 20 + TOKEN_STRUCT.size + N_SCORED * (N_VOCAB + 4) * 2
ORDER = ("A1", "B1", "A2", "B2", "PLE-B", "PLE-C")
BASE_REPO = "ggml-org/Qwen4-35B-A3B-GGUF"
AD_REPO = "AtomicChat/Qwen4-35B-A3B-GGUF"
BASE_FILES = tuple(f"Qwen4-35B-A3B-Q4_K_M-{i:05d}-of-00003.gguf" for i in range(1, 4))
AD_FILE = "Qwen4-35B-A3B-AD-Q4_K_M-v2.gguf"
PLE_FILE = "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
AD_HASH = "17bf33d82161f7e15a0a7af4586c0d70a0398245abe1c41c107815b7e0960531"
PLE_HASH = "f1ff5ab69df9530bbb40f7a534550e861a1d7acc10c3358c06c486273bf069c6"
REF_REPO = "Qwen/Qwen4-35B-A3B"
GB = 10**9
NUM = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_llama_cuda(archive, work, source_sha256):
    if sha256(archive) != source_sha256:
        raise ValueError("llama.cpp archive SHA-256 mismatch")
    root = work / f"llama-b50185a54-{source_sha256}"
    if not root.exists():
        staging = root.with_suffix(".extracting")
        staging.mkdir()
        try:
            with tarfile.open(archive, "r:*") as stream:
                stream.extractall(staging, filter="data")
            staging.rename(root)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    sources = [p.parent for p in (root / "CMakeLists.txt", *root.glob("*/CMakeLists.txt"))
               if p.is_file() and (p.parent / "tools/perplexity/perplexity.cpp").is_file()]
    if len(sources) != 1:
        raise ValueError("expected one llama.cpp source root in the archive")
    source = sources[0]
    targets = ("llama-perplexity", "llama-tokenize")
    binaries = tuple(source / "build/bin" / name for name in targets)
    if not all(p.is_file() and os.access(p, os.X_OK) for p in binaries):
        subprocess.run(["cmake", "-B", "build", "-DGGML_CUDA=ON",
                        "-DCMAKE_CUDA_ARCHITECTURES=native", "-DLLAMA_BUILD_TESTS=OFF",
                        "-DLLAMA_BUILD_EXAMPLES=OFF", "-GNinja"], cwd=source, check=True)
        jobs = subprocess.check_output(["nproc"], text=True).strip()
        subprocess.run(["cmake", "--build", "build", "--target", *targets, "-j", jobs],
                       cwd=source, check=True)
    return binaries


def guard_disk(directory, required, reclaimable=None, *, evict_below=0):
    free = shutil.disk_usage(directory).free
    if reclaimable is not None and free < max(required, evict_below):
        reclaimable.unlink(missing_ok=True)
        free = shutil.disk_usage(directory).free
    if free < required:
        raise OSError(f"{directory}: need {required:,} free bytes, have {free:,}")


def download_files(repo, names, directory, *, reclaimable=None, reserve=GB):
    from huggingface_hub import HfApi, hf_hub_download

    directory.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(repo, files_metadata=True)
    files = {f.rfilename: f for f in info.siblings}
    entries = [files[name] for name in names]
    # local_dir avoids a second hard-to-reclaim copy in the shared HF cache.
    paths = [directory / name for name in names]
    pending = sum(entry.size for entry, path in zip(entries, paths) if
                  not path.is_file() or path.stat().st_size != entry.size)
    guard_disk(directory, pending + reserve, reclaimable, evict_below=40 * GB)
    hashes = []
    for entry, path in zip(entries, paths):
        hf_hub_download(repo, entry.rfilename, revision=info.sha, local_dir=directory)
        digest = sha256(path)
        if path.stat().st_size != entry.size or (entry.lfs and digest != entry.lfs.sha256):
            raise ValueError(f"GGUF integrity check failed for {path.name}")
        hashes.append(digest)
    return paths, {"repo": repo, "revision": info.sha, "sha256": dict(zip(names, hashes)),
                   "total_bytes": sum(p.stat().st_size for p in paths)}


def read_gguf(path):
    """Read metadata needed for vocabulary and PLE layout without reading weights."""
    with path.open("rb") as stream:
        def number(fmt):
            fmt = struct.Struct("<" + fmt)
            return fmt.unpack(stream.read(fmt.size))

        def string():
            size, = number("Q")
            if size > 16 * 1024**2:
                raise ValueError("oversized GGUF string")
            return stream.read(size).decode("utf-8")

        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(kind, count=1):
            if kind in widths:
                stream.seek(widths[kind] * count, os.SEEK_CUR)
            elif kind == 8:
                for _ in range(count):
                    size, = number("Q")
                    stream.seek(size, os.SEEK_CUR)
            elif kind == 9:
                for _ in range(count):
                    item, size = number("IQ")
                    skip(item, size)
            else:
                raise ValueError(f"unknown GGUF type {kind}")

        if stream.read(4) != b"GGUF" or number("I")[0] not in (2, 3):
            raise ValueError(f"invalid GGUF header in {path}")
        tensor_count, metadata_count = number("QQ")
        vocab = None
        for _ in range(metadata_count):
            key = string()
            kind, = number("I")
            if key == "tokenizer.ggml.tokens" and kind == 9:
                item, vocab = number("IQ")
                skip(item, vocab)
            else:
                skip(kind)
        tensors = {}
        for _ in range(tensor_count):
            name = string()
            nd, = number("I")
            if not 1 <= nd <= 4 or name in tensors:
                raise ValueError(f"invalid tensor descriptor for {name}")
            dims = number(f"{nd}Q")
            dtype, _ = number("IQ")
            tensors[name] = (dims, dtype)
        return vocab, tensors


def tokenize(tokenizer, model, corpus):
    vocab, _ = read_gguf(model)
    if vocab != N_VOCAB:
        raise ValueError(f"{model.name}: expected vocabulary {N_VOCAB}, got {vocab}")
    output = subprocess.run([tokenizer, "-m", model, "-f", corpus, "--ids", "--no-escape"],
                            stdout=subprocess.PIPE, check=True, text=True).stdout
    tokens = json.loads(output)
    if len(tokens) < N_TOKENS or any(type(t) is not int or not 0 <= t < N_VOCAB for t in tokens):
        raise ValueError("invalid or insufficient tokenizer output")
    return tokens


def verify_logits(path, tokens):
    with path.open("rb") as stream:
        header = stream.read(20)
        if header != struct.pack("<8sIii", b"_logits_", N_CTX, N_VOCAB, N_CHUNK):
            raise ValueError("unexpected _logits_ header or context/chunk/vocabulary shape")
        if stream.read(TOKEN_STRUCT.size) != TOKEN_STRUCT.pack(*tokens):
            raise ValueError("reference tokens differ from tokenizer output")
        if os.fstat(stream.fileno()).st_size != LOGITS_BYTES:
            raise ValueError(f"expected exactly {LOGITS_BYTES:,} bytes in {path}")


def verify_reference(path, receipt_path, tokens, prompt_hash):
    receipt = read_json(receipt_path)
    if (receipt.get("model") != REF_REPO or
            not re.fullmatch(r"c93e56b8(?:[0-9a-f]{32})?", str(receipt.get("revision"))) or
            receipt.get("output_weight_dtype") not in {"BF16", "F32"} or
            type(receipt.get("quantized_tensor_count")) is not int or
            receipt["quantized_tensor_count"] != 0 or receipt.get("prompt_sha256") != prompt_hash):
        raise ValueError("Batch 1A receipt must attest to the pinned full-BF16 reference and corpus")
    verify_logits(path, tokens)
    if receipt.get("logits_sha256") != sha256(path):
        raise ValueError("Batch 1A reference logits SHA-256 mismatch")
    return receipt


def download_ggufs_and_tokenize(tokenizer, corpus, meta_path, work):
    meta = read_json(meta_path)
    prompt_hash = sha256(corpus)
    if (meta["sha256"] != prompt_hash or meta["held_out"] is not True or
            meta["excluded_corpus"]["overlapping_normalized_12_word_ngrams"] != 0 or
            "eval_neutral.txt" in meta["id"].lower() or "atomicchat/calib-corpora" in meta["id"].lower()):
        raise ValueError("corpus failed held-out provenance checks")
    paths, artifact = download_files(BASE_REPO, BASE_FILES, work / "baseline")
    tokens = tokenize(tokenizer, paths[0], corpus)
    if len(tokens) < 20_000 or len(tokens) != meta["tokenization"]["count"]:
        raise ValueError("corpus token count does not match verified provenance")
    tokens = tokens[:N_TOKENS]
    if hashlib.sha256(TOKEN_STRUCT.pack(*tokens)).hexdigest() != meta["tokenization"]["first_16384_int32_le_sha256"]:
        raise ValueError("token IDs differ from verified corpus prefix")
    write_json(work / "kld_tokens.json", {"n_ctx": N_CTX, "n_chunk": N_CHUNK, "n_vocab": N_VOCAB,
                                        "tokens": tokens})
    return paths, artifact, tokens, meta


def parse_kld(output):
    patterns = {
        ("mean_kld", "se_kld"): rf"Mean\s+KLD:\s*{NUM}\s*±\s*{NUM}",
        ("p99_kld",): rf"99\.0%\s+KLD:\s*{NUM}",
        ("max_kld",): rf"Maximum KLD:\s*{NUM}",
        ("mean_ppl", "se_ppl"): rf"Mean PPL\(Q\)\s*:\s*{NUM}\s*±\s*{NUM}",
        ("same_top_token_pct", "same_top_token_se_pct"): rf"Same top p:\s*{NUM}\s*±\s*{NUM}\s*%",
    }
    metrics = {}
    for fields, pattern in patterns.items():
        matches = re.findall(rf"^{pattern}[ \t]*$", output, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"missing or repeated KLD summary field {fields[0]}")
        values = matches[0]
        metrics.update(zip(fields, map(float, (values,) if isinstance(values, str) else values)))
    if (any(not math.isfinite(v) for v in metrics.values()) or
            any(metrics[k] < 0 for k in ("se_kld", "se_ppl", "same_top_token_se_pct")) or
            not 0 <= metrics["same_top_token_pct"] <= 100 or metrics["mean_ppl"] <= 0):
        raise ValueError("invalid KLD summary metrics")
    return metrics


def chunk_kld(output):
    # The table reports cumulative means to five decimal places.
    pair = rf"\s+{NUM}\s*±\s*{NUM}"
    rows = re.findall(rf"^ *(\d+){pair * 3}{pair}\s*%{pair}\s*%[ \t]*$", output, re.MULTILINE)
    if [int(row[0]) for row in rows] != list(range(1, N_CHUNK + 1)):
        raise ValueError("incomplete or out-of-order KLD chunk table")
    cumulative = [0.0, *(int(row[0]) * float(row[5]) for row in rows)]
    return [b - a for a, b in pairwise(cumulative)]


def alternating_stats(runs):
    if tuple(runs) != ORDER[:4]:
        raise ValueError("expected A1, B1, A2, B2 in alternating order")
    a1, b1, a2, b2 = runs.values()
    floor = {"kld": abs(a1["mean_kld"] - a2["mean_kld"]),
             "top1": abs(a1["same_top_token_pct"] - a2["same_top_token_pct"]) / 100}
    delta = {"kld": ((b1["mean_kld"] - a1["mean_kld"]) +
                     (b2["mean_kld"] - a2["mean_kld"])) / 2,
             "top1": ((a1["same_top_token_pct"] - b1["same_top_token_pct"]) +
                      (a2["same_top_token_pct"] - b2["same_top_token_pct"])) / 200}
    # Each context is the paired observation; repeats share those same contexts.
    diffs = [(b - a + d - c) / 2 for a, b, c, d in
             zip(*(r["chunk_kld"] for r in runs.values()), strict=True)]
    center = statistics.mean(diffs)
    half = 2.039513 * statistics.stdev(diffs) / math.sqrt(N_CHUNK) + 1e-5
    return {"floor": floor, "delta": delta, "kld_delta_ci95": [center - half, center + half],
            "ci_method": "paired context t interval from rounded cumulative chunk means"}


def kld_gate(mean_kld_arm, aa_floor, n, floor_mult=2.0, abs_eps=1e-6):
    """Stage-1 decision from ple_offload_ab_harness.py."""
    if aa_floor is None or n <= 0 or math.isnan(mean_kld_arm) or math.isnan(aa_floor):
        return {"verdict": "FAIL_CLOSED", "reason": "missing/NaN A/A floor or n=0"}
    threshold = max(floor_mult * aa_floor, abs_eps)
    return {"verdict": "PASS" if mean_kld_arm <= threshold else "FAIL", "threshold": threshold,
            "kld": mean_kld_arm, "floor": aa_floor, "n": n}


def ad_decision(runs, stats, evidence, reference, corpus, baseline, candidate):
    """Feed the AD harness when its independent deployment evidence is available."""
    if evidence is None:
        return {"verdict": "FAIL_CLOSED", "reason": "requires MTP metrics, a second A/A pair, core HBM bytes and limits"}
    # Import the original gate only when a caller supplies its supplemental evidence.
    import importlib.util
    spec = importlib.util.spec_from_file_location("ad_harness", evidence["harness"])
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    prompt_hash = corpus["sha256"]
    metrics = {}
    for label, run in runs.items():
        metrics[label] = {"prompt_sha256": prompt_hash, "kld": run["mean_kld"],
                          "top1": run["same_top_token_pct"] / 100, "mtp_logits": evidence["mtp_logits"][label]}
    controls = [{"model": "A", **metrics["A1"]}, {"model": "A2", **metrics["A2"]},
                *evidence["extra_aa_pair"]]
    result = {"corpus": corpus, "prompt_sha256": prompt_hash,
              "reference_sha256": reference["logits_sha256"],
              "reference_output_weight_dtype": reference["output_weight_dtype"],
              "reference_quantized_tensor_count": reference["quantized_tensor_count"],
              "baseline_sha256": baseline["sha256"][BASE_FILES[0]],
              "candidate_sha256": candidate["sha256"][AD_FILE],
              "runs": controls, "limits": evidence["limits"], "kld_delta_ci95": stats["kld_delta_ci95"]}
    for kind, labels, artifact in (("baseline", ("A1", "A2"), baseline),
                                   ("candidate", ("B1", "B2"), candidate)):
        result[kind] = {"prompt_sha256": prompt_hash, "total_bytes": artifact["total_bytes"],
                        "core_hbm_bytes": evidence["core_hbm_bytes"][kind]}
        for metric in ("kld", "top1", "mtp_logits"):
            result[kind][metric] = statistics.mean(metrics[label][metric] for label in labels)
    return harness.verdict(result)


def run_logged(command, log):
    print(f"Running {log.stem}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return log.read_text(encoding="utf-8", errors="replace")


def arm_command(perplexity, model, reference, label, ple=None):
    command = [perplexity, "-m", model, "--kl-divergence", "--kl-divergence-base", reference,
               "-c", "512", "--chunks", "32", "-b", "512", "-ub", "512",
               "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-ngl", "99"]
    if label == "PLE-C":
        if ple is None:
            raise ValueError("PLE-C requires the Q8_0 PLE shard")
        command += ["--ple", ple]
    if label.startswith("PLE-"):
        command += ["-ot", "per_layer_token_embd=CPU"]
    return command


def run_kld_arms(perplexity, tokenizer, corpus_path, work, ref_path, ref, paths, baseline,
                 tokens, corpus, evidence):
    (ad,), candidate = download_files(AD_REPO, (AD_FILE,), work / "atomicchat")
    if candidate["sha256"][AD_FILE] != AD_HASH:
        raise ValueError("unexpected AtomicChat AD-v2 SHA-256")
    if tokenize(tokenizer, ad, corpus_path)[:N_TOKENS] != tokens:
        raise ValueError("AD-v2 does not tokenize the evaluation prefix identically")

    def measure(label, model, reference, ple=None, suffix=""):
        log = work / f"{label}{suffix}.log"
        output = run_logged(arm_command(perplexity, model, reference, label, ple), log)
        return {**parse_kld(output), "chunk_kld": chunk_kld(output), "log": log.name}

    runs = {label: measure(label, paths[0] if label.startswith("A") else ad, ref_path)
            for label in ORDER[:4]}
    stats = alternating_stats(runs)
    common = {"reference": ref, "corpus": corpus, "baseline": baseline, "scored_positions": N_SCORED}
    write_json(work / "batch1b_ad_v2_receipt.json",
               {"experiment": "QUANT-ATOMICCHAT-AD-V2-KLD-1", **common, "candidate": candidate,
                "order": ORDER[:4], "runs": runs, **stats,
                "decision": ad_decision(runs, stats, evidence, ref, corpus, baseline, candidate)})

    (ple,), swap = download_files(AD_REPO, (PLE_FILE,), work / "atomicchat", reclaimable=ad,
                                 reserve=LOGITS_BYTES + GB)
    if swap["sha256"][PLE_FILE] != PLE_HASH:
        raise ValueError("unexpected AtomicChat PLE-only SHA-256")
    ple_name = "per_layer_token_embd.weight"
    _, tensors = read_gguf(ple)
    if tensors != {ple_name: ((128, 160003584), 8)}:
        raise ValueError("unexpected Q8_0 PLE-only tensor layout")
    holders = [t for path in paths if ple_name in (t := read_gguf(path)[1])]
    if len(holders) != 1 or len(holders[0]) <= 1 or holders[0][ple_name][0] != (128, 160003584):
        raise ValueError("unexpected baseline PLE tensor layout")
    for label in ORDER[4:]:
        runs[label] = measure(label, paths[0], ref_path, ple if label == "PLE-C" else None)

    # A direct comparison to baseline distributions detects changes that can cancel
    # when subtracting two mean divergences to BF16.
    baseline_logits = work / "batch1b_a1.logits"
    guard_disk(work, LOGITS_BYTES + GB, ad, evict_below=40 * GB)
    save_command = arm_command(perplexity, paths[0], baseline_logits, "A1")
    save_command.remove("--kl-divergence")
    save_command.extend(["-f", corpus_path, "--no-escape"])
    run_logged(save_command, work / "A1-save.log")
    verify_logits(baseline_logits, tokens)
    direct = {label: measure(label, paths[0], baseline_logits, ple if label == "PLE-C" else None,
                             suffix="-vs-A1") for label in ("A2", "PLE-B", "PLE-C")}
    floor = abs(direct["A2"]["mean_kld"])
    decisions = {label: kld_gate(direct[label]["mean_kld"], floor, N_SCORED) for label in ORDER[4:]}
    write_json(work / "batch1b_ple_kld_receipt.json",
               {"experiment": "QWEN4-PLE-OFFLOAD-AND-Q8-AB-1", **common, "ple_swap": swap,
                "order": ["A1", "A2", *ORDER[4:]], "runs": {k: runs[k] for k in ("A1", "A2", *ORDER[4:])},
                "direct_to_baseline": direct, "decisions": decisions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tarball", type=Path, required=True,
                        help="uploaded production-consolidated-v13.1@b50185a54 source")
    parser.add_argument("--source-sha256", required=True, help="trusted SHA-256 of the pinned uploaded tarball")
    parser.add_argument("--corpus", type=Path, default=Path(__file__).with_name("heldout_kld_corpus.txt"))
    parser.add_argument("--corpus-meta", type=Path, default=Path(__file__).with_name("heldout_kld_corpus.meta.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("/content/batch1b_out"))
    parser.add_argument("--ref-logits", type=Path, default=Path("/content/batch1a_out/qwen4_bf16_ref.logits"))
    parser.add_argument("--ref-meta", type=Path,
                        help="Batch 1A JSON with model, revision, output_weight_dtype, quantized_tensor_count, "
                             "prompt_sha256 and logits_sha256 (defaults to reference path with .meta.json suffix)")
    parser.add_argument("--ad-evidence", type=Path,
                        help="JSON with harness path, extra_aa_pair, mtp_logits, core_hbm_bytes and limits")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    perplexity, tokenizer = build_llama_cuda(args.source_tarball, work, args.source_sha256)
    paths, baseline, tokens, corpus = download_ggufs_and_tokenize(tokenizer, args.corpus, args.corpus_meta, work)
    ref = verify_reference(args.ref_logits, args.ref_meta or args.ref_logits.with_suffix(".meta.json"),
                           tokens, corpus["sha256"])
    run_kld_arms(perplexity, tokenizer, args.corpus, work, args.ref_logits, ref, paths, baseline, tokens,
                 corpus, read_json(args.ad_evidence) if args.ad_evidence else None)


if __name__ == "__main__":
    main()
