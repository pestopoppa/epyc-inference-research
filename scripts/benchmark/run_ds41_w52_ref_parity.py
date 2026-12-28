"""Measure full-vocabulary CPU logits for a shared synthetic DeepSeek-V4.1 trunk.

Requires PyTorch with FP4/FP8 dtype definitions, NumPy, SymPy, tokenizers,
the local gguf-py, a C compiler, and the pinned llama.cpp build.
"""

import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import torch

ROOT = Path("/mnt/raid0/llm")
REPO = ROOT / "llama.cpp"
RELEASE = ROOT / "models/deepseek-ai/DeepSeek-V4.1-Flash"
BUILD = ROOT / "kernels/builds/cpu-20261228-3c53936fc-v14.1"
AUDIT = ROOT / "epyc-root/research/deep-dives/intake-digests/2026-09-23-ids-1498-1527.md"
RECEIPT = ROOT / "tmp/ds41_w52_ref_parity_receipt.json"
COMMIT = "3c53936fc"
PIN = ["nice", "-n", "19", "taskset", "-c", "38-39"]
SERVER_URL = "http://127.0.0.1:18481"
CTX = 64
VOCAB = ["<unk>", "<s>", "</s>"] + [f"t{i:02}" for i in range(3, 64)]
PROMPTS = (
    (7,),
    (4, 17, 7, 17, 3, 42, 10, 8),
    (13, 5, 23, 9, 41, 12, 12, 19, 39, 61, 7, 19, 9, 5, 22, 8, 63),
)
SEED = 5201

# Raw logits are exposed by the build's C API. The HTTP API is independently
# checked against them using the server's pre-sampling top-5 logprobs.
LOGITS_SOURCE = r"""
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 64;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int n;
    while (scanf("%d", &n) == 1) {
        llama_token tokens[64];
        if (n < 1 || n > 64) return 4;
        for (int i = 0; i < n; ++i) {
            if (scanf("%d", &tokens[i]) != 1) return 5;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_decode(ctx, llama_batch_get_one(tokens, n)) != 0) return 6;
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits || fwrite(logits, sizeof(float), vocab, stdout) != (size_t) vocab) return 7;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
"""


def sparse_attn(q, kv, sink, indices, scale):
    valid = indices >= 0
    batch = torch.arange(q.shape[0], device=q.device)[:, None, None]
    selected = kv[batch, indices.clamp_min(0).long()].float()
    selected = selected.masked_fill(~valid[..., None], 0)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), selected) * scale
    scores = scores.masked_fill(~valid.unsqueeze(2), -torch.inf)
    sink = sink.float().view(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
    return torch.einsum("bshk,bskd->bshd", probs, selected).to(q.dtype)


def hc_split_sinkhorn(mixes, scale, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    pre, post, comb = mixes.split((hc_mult, hc_mult, hc_mult**2), dim=-1)
    pre_base, post_base, comb_base = base.split((hc_mult, hc_mult, hc_mult**2))
    pre = (pre * scale[0] + pre_base).sigmoid() + eps
    post = 2 * (post * scale[1] + post_base).sigmoid()
    comb = (comb * scale[2] + comb_base).unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def fp8_act_quant(x, block_size, scale_fmt, scale_dtype, inplace):
    assert inplace and scale_fmt == "ue8m0" and scale_dtype == torch.float8_e8m0fnu
    blocks = x.float().unflatten(-1, (-1, block_size))
    scale = torch.exp2((blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448).log2().ceil())
    values = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    return x.copy_(values.flatten(-2))


def fp4_act_quant(x, block_size, inplace, scale_dtype=torch.float8_e8m0fnu):
    assert inplace
    blocks = x.float().unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        scale = (amax.clamp_min(6 * 2.0**-9) / 6).to(scale_dtype).float()
    else:
        assert scale_dtype == torch.float8_e8m0fnu
        scale = torch.exp2((amax.clamp_min(6 * 2.0**-126) / 6).log2().ceil())
    magnitude = (blocks / scale).abs().clamp_max(6)
    levels = blocks.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    midpoints = (levels[:-1] + levels[1:]) / 2
    lower = torch.bucketize(magnitude, midpoints)
    # At exact midpoints choose the encoding with an even low bit.
    index = lower + ((magnitude == midpoints[lower.clamp_max(6)]) & (lower % 2 == 1))
    values = torch.copysign(levels[index] * scale, blocks)
    return x.copy_(values.flatten(-2))


def unused_gemm(*args, **kwargs):
    raise AssertionError("Synthetic linear weights must use the official unquantized path")


def load_reference():
    from importlib.util import module_from_spec, spec_from_file_location

    inference = RELEASE / "inference"
    kernel = ModuleType("kernel")
    kernel.sparse_attn = sparse_attn
    kernel.hc_split_sinkhorn = hc_split_sinkhorn
    kernel.act_quant = fp8_act_quant
    kernel.fp4_act_quant = fp4_act_quant
    kernel.fp8_gemm = kernel.fp4_gemm = unused_gemm
    # Text-only fixture. Keep Pillow and the image loader out of the CPU harness.
    image = ModuleType("image_processor")
    image.IMAGE_START, image.IMAGE, image.IMAGE_NEW_LINE, image.IMAGE_END = range(4)
    spec = spec_from_file_location("ds41_w52_official", inference / "model.py")
    official = module_from_spec(spec)
    with patch.dict(sys.modules, {"kernel": kernel, "image_processor": image, spec.name: official}):
        sys.path.insert(0, str(inference))
        try:
            spec.loader.exec_module(official)
        finally:
            sys.path.pop(0)
    return official


@torch.no_grad()
def fixture(official):
    from tokenizers import Tokenizer, models

    class TinyTokenizer:
        backend_tokenizer = Tokenizer(models.WordLevel({token: i for i, token in enumerate(VOCAB)}))

        def __len__(self):
            return len(VOCAB)

    args = official.ModelArgs(
        dtype="bf16", expert_dtype=None, temperature=0,
        max_batch_size=1, max_seq_len=CTX, vocab_size=len(VOCAB), dim=64, moe_inter_dim=64,
        n_layers=4, n_mtp_layers=0, n_heads=4, q_lora_rank=32,
        head_dim=64, rope_head_dim=16, o_groups=2, o_lora_rank=16, window_size=4,
        compress_ratios=(0, 2, 2, 1), kv_source_layers=(1, 3), index_source_layers=(1, 3),
        compress_rope_theta=160000, original_seq_len=0,
        index_n_heads=2, index_head_dim=64, index_topk=3,
        n_routed_experts=4, n_activated_experts=2, route_scale=1.5, swiglu_limit=10.0,
        engram_layer_ids=(1,), engram_max_ngram_size=3, engram_vocab_size=11,
        engram_num_embeddings=(60,), engram_n_heads=2, engram_head_dim=32,
        engram_compressed_vocab_size=len(VOCAB),
    )
    model = official.Transformer(args, TinyTokenizer()).float().eval()
    table = model.layers[1].engram.embed
    # Keep the official native table lookup and promote its BF16 output for the FP32 trunk.
    table.weight.data = table.weight.data.to(torch.float8_e4m3fn)
    table.scale.data = torch.ones_like(table.scale, dtype=torch.float32).to(torch.float8_e8m0fnu)
    table.register_forward_hook(lambda _module, _inputs, output: output.float())
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    for name, param in model.named_parameters():
        if param is table.scale:
            continue
        noise = torch.randn(param.shape, generator=rng)
        if "norm.weight" in name or name.endswith((".q_weight", ".k_weight")):
            values = 1 + 0.15 * noise
        elif name.endswith("_scale"):
            values = 0.5 + 0.1 * noise
        elif name.endswith("embed.weight"):
            values = 0.5 * noise
        elif param.ndim == 1:
            values = 0.35 * noise
        else:
            values = (0.7 / math.sqrt(param.shape[-1])) * noise
        if name.endswith((".w1.weight", ".w3.weight")):
            values[:2] *= 19
        if name.endswith(".w2.weight"):
            values[:, :2] *= 0.015
        # Both exports represent the same values. HC, norms, and router biases
        # stay F32 in both GGUFs, consistent with ordinary mixed-F16 GGUF.
        if half_weight(name, param):
            values = values.half().float()
        param.copy_(values)
    return args, model


def half_weight(name, tensor):
    return tensor.ndim >= 2 and not (
        "hc_" in name or ".engram." in name and not name.endswith(".wkv.weight")
    )


DIRECT = {
    "attn_norm.weight": "attn_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "attn.attn_sink": "attn_sinks.weight",
    "attn.wq_a.weight": "attn_q_a.weight",
    "attn.q_norm.weight": "attn_q_a_norm.weight",
    "attn.wq_b.weight": "attn_q_b.weight",
    "attn.wkv.weight": "attn_kv.weight",
    "attn.kv_norm.weight": "attn_kv_a_norm.weight",
    "attn.wo_a.weight": "attn_output_a.weight",
    "attn.wo_b.weight": "attn_output_b.weight",
    "attn.compressor.wkv.weight": "attn_compressor_kv.weight",
    "attn.compressor.wgate.weight": "attn_compressor_gate.weight",
    "attn.compressor.norm.weight": "attn_compressor_norm.weight",
    "attn.indexer.wq_b.weight": "indexer.attn_q_b.weight",
    "attn.indexer.weights_proj.weight": "indexer.proj.weight",
    "attn.indexer.wk.weight": "indexer.attn_k.weight",
    "attn.indexer.k_norm.weight": "indexer.k_norm.weight",
    "ffn.gate.weight": "ffn_gate_inp.weight",
    "ffn.gate.bias": "exp_probs_b.bias",
    "engram.wkv.weight": "engram_kv.weight",
} | {
    f"hc_{stage}_{part}": f"hc_{stage}_{part}.weight"
    for stage in ("attn", "ffn") for part in ("fn", "base", "scale")
}


def tensor_map(model):
    state = model.state_dict()
    tensors = {}

    def add(source, destination):
        weight = state.pop(source)
        tensors[destination] = (weight, half_weight(source, weight))

    for source, destination in (
        ("embed.weight", "token_embd.weight"),
        ("norm.weight", "output_norm.weight"),
        ("head.weight", "output.weight"),
    ):
        add(source, destination)

    for i, layer in enumerate(model.layers):
        source, target = f"layers.{i}.", f"blk.{i}."
        for upstream, gguf_name in DIRECT.items():
            if source + upstream in state:
                add(source + upstream, target + gguf_name)
        for official, gguf_name in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
            add(f"{source}ffn.shared_experts.{official}.weight", f"{target}ffn_{gguf_name}_shexp.weight")
            weights = torch.stack([
                state.pop(f"{source}ffn.experts.{expert}.{official}.weight")
                for expert in range(len(layer.ffn.experts))
            ])
            tensors[f"{target}ffn_{gguf_name}_exps.weight"] = (weights, True)
        if layer.engram is not None:
            weights = state.pop(source + "engram.embed.weight").float()
            scales = state.pop(source + "engram.embed.scale").float()
            table = weights.unflatten(-1, (-1, layer.engram.embed.block_size)) * scales.unsqueeze(-1)
            tensors["per_layer_token_embd.weight"] = (table.flatten(-2).bfloat16().float(), False)
            q_weight = state.pop(source + "engram.q_weight")
            k_weight = state.pop(source + "engram.k_weight")
            tensors[target + "engram_gate.weight"] = (q_weight * k_weight, False)
    if state:
        raise ValueError(f"Unmapped reference weights: {sorted(state)}")
    return tensors


def export_gguf(path, args, model, use_f16):
    sys.path.insert(0, str(REPO / "gguf-py"))
    try:
        import gguf
    finally:
        sys.path.pop(0)

    arch = "deepseek41"
    file_type = gguf.LlamaFileType.MOSTLY_F16 if use_f16 else gguf.LlamaFileType.ALL_F32
    writer = gguf.GGUFWriter(path, arch)
    writer.add_name("DS41-W-52 synthetic CPU parity")
    writer.add_file_type(file_type)
    writer.add_vocab_size(args.vocab_size)
    writer.add_context_length(args.max_seq_len)
    writer.add_embedding_length(args.dim)
    writer.add_feed_forward_length(args.moe_inter_dim)
    writer.add_block_count(args.n_layers)
    writer.add_head_count(args.n_heads)
    writer.add_head_count_kv(1)
    writer.add_key_length(args.head_dim)
    writer.add_value_length(args.head_dim)
    writer.add_layer_norm_rms_eps(args.norm_eps)
    writer.add_q_lora_rank(args.q_lora_rank)
    writer.add_sliding_window(args.window_size)
    writer.add_rope_dimension_count(args.rope_head_dim)
    writer.add_rope_freq_base(args.rope_theta)
    writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
    writer.add_expert_count(args.n_routed_experts)
    writer.add_expert_used_count(args.n_activated_experts)
    writer.add_expert_shared_count(args.n_shared_experts)
    writer.add_expert_feed_forward_length(args.moe_inter_dim)
    writer.add_expert_weights_scale(args.route_scale)
    writer.add_expert_weights_norm(args.norm_topk_prob)
    writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
    writer.add_swiglu_clamp_exp([args.swiglu_limit] * args.n_layers)
    writer.add_swiglu_clamp_shexp([args.swiglu_limit] * args.n_layers)
    writer.add_indexer_head_count(args.index_n_heads)
    writer.add_indexer_key_length(args.index_head_dim)
    writer.add_indexer_top_k(args.index_topk)
    writer.add_attention_output_group_count(args.o_groups)
    writer.add_attention_output_lora_rank(args.o_lora_rank)
    writer.add_attention_compress_rope_freq_base(args.compress_rope_theta)
    kind = gguf.GGUFValueType
    for key, values in (
        ("attention.compress_ratios", args.compress_ratios),
        ("attention.kv_source_layers", args.kv_source_layers),
        ("attention.indexer.source_layers", args.index_source_layers),
        ("ple.layers", args.engram_layer_ids),
        ("engram.token_map", model.engram_hash.token_map.tolist()),
    ):
        writer.add_key_value(f"{arch}.{key}", values, kind.ARRAY, kind.UINT32)
    writer.add_hyper_connection_count(args.hc_mult)
    writer.add_hyper_connection_sinkhorn_iterations(args.hc_sinkhorn_iters)
    writer.add_hyper_connection_epsilon(args.hc_eps)

    writer.add_tokenizer_model("llama")
    writer.add_token_list(VOCAB)
    writer.add_token_scores([0.0] * len(VOCAB))
    writer.add_token_types([2, 3, 3] + [1] * (len(VOCAB) - 3))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    hash_state = model.engram_hash
    writer.add_uint32(f"{arch}.ple.ngram_size", args.engram_max_ngram_size)
    writer.add_uint32(f"{arch}.ple.heads_per_ngram", args.engram_n_heads)
    writer.add_uint32(f"{arch}.embedding_length_per_layer_input", args.engram_head_dim)
    writer.add_uint32(f"{arch}.engram.pad_token_id", args.engram_pad_id)
    for key, tensor in (
        ("layer_multipliers", hash_state.multipliers),
        ("head_offsets", hash_state.offsets),
        ("head_vocab_sizes", hash_state.primes),
    ):
        writer.add_key_value(f"{arch}.ple.{key}", tensor.flatten().tolist(), kind.ARRAY, kind.UINT64)
    for name, (weight, half) in sorted(tensor_map(model).items()):
        storage = weight.half() if use_f16 and half else weight
        writer.add_tensor(name, np.ascontiguousarray(storage.numpy()))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()


def reference_logits(official, model, activation_quant):
    def no_quant(x, *_args, **_kwargs):
        return x

    with patch.object(official, "act_quant", fp8_act_quant if activation_quant else no_quant), \
         patch.object(official, "fp4_act_quant", fp4_act_quant if activation_quant else no_quant):
        rows = []
        for prompt in PROMPTS:
            tokens, logits, _ = model(torch.tensor([prompt]))
            if tokens.item() != logits.argmax().item():
                raise RuntimeError("Reference did not greedily select the maximum logit")
            rows.append(logits[0].numpy())
    return np.stack(rows)


def build_probe(directory):
    archive = subprocess.check_output(
        ["git", "-C", str(REPO), "archive", COMMIT, "include/llama.h", "ggml/include"],
    )
    subprocess.run(["tar", "-x", "-C", str(directory)], input=archive, check=True)
    source = directory / "probe.c"
    source.write_text(LOGITS_SOURCE)
    exe = directory / "logits-probe"
    subprocess.run([
        "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        "-I", str(directory / "include"), "-I", str(directory / "ggml/include"),
        str(source), "-L", str(BUILD / "bin"), f"-Wl,-rpath,{BUILD / 'bin'}", "-lllama", "-o", str(exe),
    ], check=True)
    return exe


def cpu_env():
    return dict(os.environ, HIP_VISIBLE_DEVICES="-1")


def probe_logits(exe, model_path):
    payload = "".join(f"{len(prompt)} {' '.join(map(str, prompt))}\n" for prompt in PROMPTS)
    result = subprocess.run(
        [*PIN, str(exe), str(model_path)], input=payload.encode(),
        capture_output=True, env=cpu_env(), timeout=60, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return np.frombuffer(result.stdout, dtype=np.float32).reshape(len(PROMPTS), len(VOCAB))


HTTP = build_opener(ProxyHandler({}))


def server_request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(SERVER_URL + path, data=data, headers={"Content-Type": "application/json"})
    with HTTP.open(request, timeout=5) as response:
        return json.load(response)


@contextmanager
def local_server(model_path, log_path):
    # Fail before any requests if the sandbox port is already in use.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 18481))

    cmd = [
        *PIN, str(BUILD / "bin/llama-server"), "-m", str(model_path),
        "--host", "127.0.0.1", "--port", "18481",
        "-t", "2", "-tb", "2", "-ngl", "0", "-np", "1",
        "-c", str(CTX), "-b", str(CTX), "-ub", str(CTX),
        "-fa", "off", "-ctk", "f32", "-ctv", "f32", "--no-warmup",
    ]
    with log_path.open("w") as log, subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, env=cpu_env(),
    ) as process:
        try:
            deadline = time.monotonic() + 30
            while process.poll() is None and time.monotonic() < deadline:
                # Wait until this child reports its bind before issuing any HTTP request.
                log_text = log_path.read_text()
                if SERVER_URL in log_text or "server is listening" in log_text:
                    try:
                        ready = server_request("/health")["status"] == "ok"
                    except (URLError, TimeoutError):
                        ready = False
                    if ready:
                        yield cmd
                        return
                time.sleep(0.1)
            raise RuntimeError(f"Parity server did not start:\n{log_path.read_text()}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def top5(logits):
    return np.argsort(-logits, kind="stable")[:5].tolist()


def log_softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    return values - np.logaddexp.reduce(values)


def compare(reference, actual):
    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(actual, dtype=np.float64)
    if ref.shape != got.shape or ref.ndim != 1 or ref.size < 5:
        raise ValueError("Expected equally sized full-vocabulary logit vectors")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError("Expected finite logits")
    ref_top, got_top = top5(ref), top5(got)
    p, q = log_softmax(ref), log_softmax(got)
    return {
        "cosine_similarity": float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got))),
        "max_abs_err": float(np.max(np.abs(ref - got))),
        "top1_match_pct": 100.0 * (ref_top[0] == got_top[0]),
        "top5_overlap_pct": 20.0 * len(set(ref_top) & set(got_top)),
        "kl_ref_to_port_nats": max(0.0, float(np.dot(np.exp(p), p - q))),
    }


def summarize(rows):
    summary = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
    summary["max_abs_err"] = max(row["max_abs_err"] for row in rows)
    return summary


def top_logprobs(logits):
    logp = log_softmax(logits)
    return [{"id": i, "logprob": float(logp[i])} for i in top5(logits)]


def server_rows():
    rows = []
    for prompt in PROMPTS:
        data = server_request("/completion", {
            "prompt": list(prompt), "n_predict": 1, "temperature": 0.0,
            "n_probs": 5, "post_sampling_probs": False, "return_tokens": True,
            "ignore_eos": False, "cache_prompt": False,
        })
        prob = data["completion_probabilities"][0]
        if (len(prob["top_logprobs"]) != 5 or data["tokens"] != [prob["id"]]
                or data["tokens_evaluated"] != len(prompt)):
            raise RuntimeError(f"Unexpected server token/logprob response: {data}")
        rows.append({"greedy": prob["id"], "top5": [
            {"id": p["id"], "logprob": p["logprob"]} for p in prob["top_logprobs"]
        ]})
    return rows


def server_check(logits, server):
    ids = top5(logits)
    server_ids = [entry["id"] for entry in server["top5"]]
    logp = log_softmax(logits)
    return {
        "greedy_match": ids[0] == server["greedy"],
        "top5_order_match": ids == server_ids,
        "max_top5_logprob_abs_err": max(
            abs(logp[entry["id"]] - entry["logprob"]) for entry in server["top5"]
        ),
    }


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def release_provenance():
    config_path = RELEASE / "config.json"
    inference_path = RELEASE / "inference/config.json"
    config = json.loads(config_path.read_text())
    inference = json.loads(inference_path.read_text())
    values = {
        "dtype": inference["dtype"],
        "expert_dtype": inference["expert_dtype"],
        "scale_fmt": config["quantization_config"]["scale_fmt"],
    }
    if tuple(values.values()) != ("fp8", "fp4", "ue8m0"):
        raise ValueError(f"Unexpected release dtypes: {values}")
    return {
        "intake_audit": "intake-1508#04",
        "audit_source": f"{AUDIT}#intake-1508record",
        "audit_scope": "GLM-5.3-Flash FP8-grid precedent applied as a provenance rule",
        "release_formats": values,
        "release_config": str(config_path),
        "release_config_sha256": sha256(config_path),
        "official_inference_config": str(inference_path),
        "official_inference_config_sha256": sha256(inference_path),
        "full_scale_bf16_reference_kind": "dequantized_from_quant",
        "fixture_reference_kind": "synthetic",
    }


def main():
    if os.sched_getaffinity(0) != {38, 39} or os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Launch with HIP_VISIBLE_DEVICES=-1 nice -n 19 taskset -c 38-39")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    build_info = json.loads((BUILD / "BUILD_INFO.json").read_text())
    if build_info["commit"] != COMMIT:
        raise RuntimeError(f"Expected build {COMMIT}, got {build_info['commit']}")
    official = load_reference()
    args, model = fixture(official)
    matched = reference_logits(official, model, activation_quant=False)
    quantized = reference_logits(official, model, activation_quant=True)
    receipt = {
        "schema": "epyc.ds41.w52_ref_parity.v1",
        "build": build_info,
        "build_sha256": {
            name: sha256(BUILD / "bin" / name) for name in ("llama-server", "libllama.so")
        },
        "provenance": release_provenance(),
        "official_model": {"path": official.__file__, "sha256": sha256(Path(official.__file__))},
        "torch_version": torch.__version__,
        "fixture": {
            "seed": SEED, "config": vars(args), "architecture": "deepseek41",
            "weight_policy": "Identical values in both GGUFs and FP32 PyTorch; F16 matrices sampled on the F16 grid.",
            "engram_policy": "Canonical F32 table with the official token map, primes, and multipliers; gate stores q_weight*k_weight.",
        },
        "reference_modes": {
            "matched_f32_cache": "Official FP32 Transformer with in-place activation quantization bypassed to match F32 caches and index math.",
            "official_activation_quant": "Same FP32 Transformer with CPU emulation of official E4M3 raw KV and E2M1 compressed KV/indexer quant-dequant.",
        },
        "runtime": {"cpus": [38, 39], "nice": os.nice(0), "gpu_layers": 0, "threads": 2, "loopback": SERVER_URL},
        "raw_logits_api": "llama_get_logits_ith from the same build's libllama.so",
        "port_findings": [{
            "fixture_variant": "32-wide attention and indexer heads",
            "observed": "SIGABRT during CPU graph reservation in build_raw_attention / ggml_reshape_2d.",
            "source": "src/llama-kv-cache.cpp forces DSA K rotation for equal widths; build_input_k_rot starts at 64.",
            "parity_fixture": "64-wide attention and indexer heads",
        }],
        "aggregation": "Arithmetic mean over prompts except max_abs_err, which is the global maximum.",
        "results": {},
    }
    with tempfile.TemporaryDirectory(prefix="ds41-w52-") as temp:
        directory = Path(temp)
        probe = build_probe(directory)
        for storage in ("f32", "f16"):
            path = directory / f"synthetic-{storage}.gguf"
            export_gguf(path, args, model, use_f16=storage == "f16")
            actual = probe_logits(probe, path)
            with local_server(path, directory / "server.log") as command:
                http_rows = server_rows()
            rows = []
            for prompt, ref, quant, got, http in zip(PROMPTS, matched, quantized, actual, http_rows, strict=True):
                rows.append({
                    "prompt_ids": prompt,
                    "matched_f32_cache": compare(ref, got),
                    "official_activation_quant": compare(quant, got),
                    "reference_quantization_delta": compare(ref, quant),
                    "reference_f32": {"logits": ref.tolist(), "greedy": int(ref.argmax()), "top5": top_logprobs(ref)},
                    "reference_fake_quant": {"logits": quant.tolist(), "greedy": int(quant.argmax()), "top5": top_logprobs(quant)},
                    "port": {"logits": got.tolist(), "greedy": int(got.argmax()), "top5": top_logprobs(got)},
                    "server": http,
                    "server_vs_probe": server_check(got, http),
                })
            result = {
                "gguf_sha256": sha256(path),
                "server_command": command,
                "prompts": rows,
                "summary": {
                    mode: summarize([row[mode] for row in rows])
                    for mode in ("matched_f32_cache", "official_activation_quant", "reference_quantization_delta")
                },
                "server_vs_probe_summary": {
                    "greedy_matches": sum(row["server_vs_probe"]["greedy_match"] for row in rows),
                    "ordered_top5_matches": sum(row["server_vs_probe"]["top5_order_match"] for row in rows),
                    "max_top5_logprob_abs_err": max(
                        row["server_vs_probe"]["max_top5_logprob_abs_err"] for row in rows
                    ),
                },
            }
            receipt["results"][storage] = result
            print(storage, json.dumps(result["summary"], allow_nan=False), flush=True)

    with tempfile.NamedTemporaryFile(mode="w", dir=RECEIPT.parent, delete=False) as out:
        json.dump(receipt, out, indent=2, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(RECEIPT)
    print(RECEIPT)


if __name__ == "__main__":
    main()
