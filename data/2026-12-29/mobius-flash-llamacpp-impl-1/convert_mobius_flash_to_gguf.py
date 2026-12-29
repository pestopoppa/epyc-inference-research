#!/usr/bin/env python3
"""Convert the MOBIUS-1 Flash BF16 decision model to GGUF."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent / "gguf-py"))
import gguf

ROOT = Path("/mnt/raid0/llm/models/mobius_1_flash")
ARCH = "mobius-flash"
PROJECTIONS = {
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.in_proj_a": "ssm_alpha",
    "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.out_proj": "ssm_out",
}
LAYER_NAMES = {
    **{k + ".weight": v + ".weight" for k, v in PROJECTIONS.items()},
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.norm.weight": "ssm_norm.weight",
}


def tile_heads(name: str, x: torch.Tensor, factor: str = "") -> torch.Tensor:
    # ggml broadcasts K heads modulo 16. HF groups two consecutive V heads per K.
    def tile(t, width):
        return t.unflatten(0, (16, 2, width)).transpose(0, 1).reshape_as(t)

    if name == "ssm_out" and factor != "lora_b":
        return tile(x.T, 128).T.contiguous()
    if factor != "lora_a":
        if name in ("attn_qkv", "ssm_conv1d"):
            return torch.cat((x[:4096], tile(x[4096:], 128)))
        if name == "attn_gate":
            return tile(x, 128)
        if name in ("ssm_alpha", "ssm_beta", "ssm_dt", "ssm_a"):
            return tile(x, 1)
    return x


def convert(name, x):
    name = name.removeprefix("model.language_model.")
    if name == "embed_tokens.weight":
        return "token_embd.weight", x
    if name == "norm.weight":
        return "output_norm.weight", x.float() + 1
    prefix, layer, key = name.split(".", 2)
    if prefix != "layers" or not 0 <= int(layer) < 32:
        raise ValueError(name)
    dest = LAYER_NAMES[key]
    if key.endswith("norm.weight"):
        x = x.float()
        if key != "linear_attn.norm.weight":
            x = x + 1
    elif key == "linear_attn.A_log":
        x = -x.float().exp()
    elif key == "linear_attn.dt_bias":
        x = x.float()
    elif key == "linear_attn.conv1d.weight":
        x = x.squeeze(1).float()
    return f"blk.{layer}.{dest}", tile_heads(dest.split(".")[0], x)


def tokenizer(w, src, size):
    tok = json.loads((src / "tokenizer.json").read_text())
    tokens = [f"[PAD{i}]" for i in range(size)]
    types = [gguf.TokenType.UNUSED] * size
    for token, i in tok["model"]["vocab"].items():
        tokens[i], types[i] = token, gguf.TokenType.NORMAL
    for item in tok["added_tokens"]:
        i, token = item["id"], item["content"]
        tokens[i] = token
        control = item["special"] or (token.startswith("<|") and token.endswith("|>"))
        types[i] = gguf.TokenType.CONTROL if control else gguf.TokenType.USER_DEFINED
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen35")
    w.add_token_list(tokens)
    w.add_token_types(types)
    gguf.SpecialVocab(src, load_merges=True).add_to_gguf(w)


def metadata(w, src):
    c = json.loads((src / "config.json").read_text())["text_config"]
    d = json.loads((src / "decision_config.json").read_text())
    blocks = d["recurrence"]["blocks"]
    steps = d["recurrence"]["steps"]
    if (c["num_hidden_layers"], c["vocab_size"], len(d["codes"]), blocks, steps) != (
        32, 248320, 255, [[4, 8], [8, 12], [12, 16]], [0.5, 0.5]
    ):
        raise ValueError("Unexpected MOBIUS-1 Flash configuration")
    w.add_type(gguf.GGUFType.MODEL)
    w.add_name(d["member"])
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    w.add_uint32("mobius_flash.version", 1)
    w.add_string("mobius_flash.decision_format", d["format_id"])
    w.add_string("mobius_flash.prompt_layout", d["layout"])
    w.add_string("mobius_flash.attention_mask", d["mode"])
    w.add_string("mobius_flash.readout", "cls_out_fp32")
    w.add_uint32("mobius_flash.max_answer_codes", d["max_options"])
    w.add_uint32("mobius_flash.max_questions", d["question_list"]["most"])
    w.add_uint32("mobius_flash.weight_layer_count", c["num_hidden_layers"])
    w.add_uint32("mobius_flash.recurrence.block_count", len(blocks))
    w.add_key_value("mobius_flash.recurrence.block_bounds", [i for b in blocks for i in b],
                    gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    w.add_uint32("mobius_flash.recurrence.pass_count", len(steps))
    w.add_array("mobius_flash.recurrence.steps", steps)
    w.add_string("mobius_flash.lora_mode", "branch_local")
    w.add_block_count(c["num_hidden_layers"] + (len(steps) - 1) * sum(b - a for a, b in blocks))
    w.add_context_length(c["max_position_embeddings"])
    w.add_embedding_length(c["hidden_size"])
    w.add_feed_forward_length(c["intermediate_size"])
    w.add_head_count(c["num_attention_heads"])
    w.add_head_count_kv(c["num_key_value_heads"])
    w.add_key_length(c["head_dim"])
    w.add_value_length(c["head_dim"])
    w.add_layer_norm_rms_eps(c["rms_norm_eps"])
    w.add_full_attention_interval(c["full_attention_interval"])
    rope = c["rope_parameters"]
    w.add_rope_dimension_count(int(c["head_dim"] * rope["partial_rotary_factor"]))
    w.add_rope_dimension_sections(rope["mrope_section"] + [0])
    w.add_rope_freq_base(float(rope["rope_theta"]))
    w.add_ssm_conv_kernel(c["linear_conv_kernel_dim"])
    w.add_ssm_inner_size(c["linear_value_head_dim"] * c["linear_num_value_heads"])
    w.add_ssm_state_size(c["linear_key_head_dim"])
    w.add_ssm_time_step_rank(c["linear_num_value_heads"])
    w.add_ssm_group_count(c["linear_num_key_heads"])
    w.add_pooling_type(gguf.PoolingType.LAST)
    w.add_classifier_output_labels(d["codes"])
    w.add_vocab_size(c["vocab_size"])
    tokenizer(w, src, c["vocab_size"])


def write(w, path, count):
    if len(w.tensors[0]) != count:
        raise ValueError(f"Expected {count} tensors, got {len(w.tensors[0])}")
    path.parent.mkdir(parents=True, exist_ok=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(path, path.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "bf16")
    parser.add_argument("--outfile", type=Path, default=ROOT / "gguf/mobius-1-flash-BF16.gguf")
    args = parser.parse_args()
    w = gguf.GGUFWriter(args.outfile, ARCH)
    metadata(w, args.source)
    index = json.loads((args.source / "model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(args.source / shard, framework="pt") as f:
            for key in f.keys():
                name, x = convert(key, f.get_tensor(key))
                if x.dtype == torch.bfloat16:
                    w.add_tensor(name, x.view(torch.int16).numpy(), raw_dtype=gguf.GGMLQuantizationType.BF16)
                else:
                    w.add_tensor(name, x.numpy())
    with safe_open(args.source / "readout.safetensors", framework="pt") as f:
        w.add_tensor("cls.output.weight", f.get_tensor("readout").float().numpy())
    write(w, args.outfile, 427)


if __name__ == "__main__":
    main()
