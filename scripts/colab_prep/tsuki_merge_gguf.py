#!/usr/bin/env python3
"""Offline BF16 shard merger and dry-run GGUF/MI210 verification plan.

No subprocesses are executed. Pass --merge explicitly for CPU-only shard merging.
The plan uses the experimental llama.cpp checkout, never the frozen kernel.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import colab_common as cc

HERE = Path(__file__).resolve().parent
from colab_tsuki_qwen4_smoke import (bf16_array, bf16_bytes, projection_names, read_bf16,
                                     write_bf16)


def merge_quantized_gguf(*a, **k):
    """Master-free SR / SR-Stay merge on a quantized GGUF (see q4k_codec_and_sr_stay)."""
    from q4k_codec_and_sr_stay import merge_gguf_lora
    return merge_gguf_lora(*a, **k)


def gguf_dense_names(layer_types):
    projection_names(layer_types)
    return tuple(name for i, kind in enumerate(layer_types) for name in (
        f"blk.{i}.ssm_out.weight" if kind == "linear_attention" else f"blk.{i}.attn_output.weight",
        f"blk.{i}.ffn_down_shexp.weight"))


def tensor_type_overrides(layer_types):
    """Anchored, escaped literal regexes: exactly 80 tensors, no routed experts."""
    return tuple(f"^{re.escape(name)}$=q8_0" for name in gguf_dense_names(layer_types))


def build_plan(base_dir, delta, merged_dir, output_dir, layer_types, *,
               llama_dir, reference_gguf, heldout_file, eval_driver, task_manifest):
    """Return argv arrays only. External eval driver consumes frozen task manifest.

    Q4_K_M means llama.cpp's stock recipe (including its usual mixed K heuristics).
    Only the mixed arm adds Q8_0 overrides; inspect resulting tensor types before use.
    Eval driver defaults to the shipped offline tsuki_local_eval.py (G6 receipt per device/seed).
    """
    if Path(base_dir).resolve() == Path(merged_dir).resolve():
        raise ValueError("merge destination must differ from base")
    output, kernel = Path(output_dir), Path(llama_dir)
    bf16, pure, mixed = (str(output / name) for name in (
        "tsuki-BF16.gguf", "tsuki-Q4_K_M.gguf", "tsuki-Q4_K_M-dense-Q8_0.gguf"))
    quant = str(kernel / "build/bin/llama-quantize")
    conversion = ["python3", str(kernel / "convert_hf_to_gguf.py"), str(merged_dir),
                  "--outfile", bf16, "--outtype", "bf16"]
    mixed_argv = [quant]
    for override in tensor_type_overrides(layer_types):
        mixed_argv.extend(["--tensor-type", override])
    mixed_argv.extend([bf16, mixed, "Q4_K_M"])
    ppl = str(kernel / "build/bin/llama-perplexity")
    logits = str(output / "reference.logits")
    common = ["-f", str(heldout_file), "-c", "4096", "-ngl", "99"]
    verification = [[ppl, "-m", str(reference_gguf), *common, "--save-all-logits", logits]]
    for artifact in (pure, mixed):
        verification.extend([
            [ppl, "-m", artifact, *common, "--kl-divergence", "--kl-divergence-base", logits],
            ["python3", str(eval_driver), "--model", artifact, "--baseline", str(reference_gguf),
             "--task-manifest", str(task_manifest), "--device", "MI210",
             "--llama-dir", str(llama_dir), "--heldout-file", str(heldout_file),
             "--output", artifact + ".heldout.json"],
        ])
    return {"dry_run": True, "merge": ["python3", str(Path(__file__).resolve()),
            "--base", str(base_dir), "--delta", str(delta), "--merged", str(merged_dir), "--merge"],
            "convert": conversion, "pure": [quant, bf16, pure, "Q4_K_M"], "mixed": mixed_argv,
            "dense_q8_names": list(gguf_dense_names(layer_types)),
            "verification": {"device": "MI210", "argv": verification,
                             "requires": ["pinned binary/model/task SHA256", "A/A KLD floor",
                                          "G1-G6 receipts on both MI210 and ZEN5", "paired ABBA >=3",
                                          "confirm 80 mapped dense tensor types before eval"]},
            "eval_driver_contract": ("shipped tsuki_local_eval.py: offline llama-perplexity full-vocab KLD + "
                                     "llama-completion paired D3 (>=150) bootstrap CI + paired ABBA timing; "
                                     "no server launch; emits G6 receipt for evaluate_opsd_gates")}


def merge_bf16(base_dir, delta_path, destination, layer_types):
    """CPU-only, one shard at a time; original base is never modified.

    Delta is a full 80-tensor export, not Tsuki's 160 LoRA A/B factors.
    All shards must be BF16. Unmodified shards are copied byte for byte.
    An incomplete destination is intentionally not reusable after an error.
    """
    import numpy as np
    base, dest = Path(base_dir), Path(destination)
    if dest.exists() or dest.resolve() == base.resolve():
        raise ValueError("merge requires a fresh destination")
    expected = set(projection_names(layer_types))
    delta, _ = read_bf16(delta_path)
    if set(delta) != expected or any(len(shape) != 2 or not np.isfinite(bf16_array(shape, raw)).all()
                                    for shape, raw in delta.values()):
        raise ValueError("delta must contain exactly 80 finite BF16 matrices")
    shards = sorted(base.glob("*.safetensors"))
    if not shards:
        raise ValueError("no BF16 safetensors shards")
    # Preflight complete coverage, unique names, shape and dtype before writing anything.
    seen = set()
    for shard in shards:
        tensors, _ = read_bf16(shard)
        keys = set(tensors)
        if seen & keys:
            raise ValueError("duplicate weights across shards")
        seen |= keys
        for key in keys & expected:
            if delta[key][0] != tensors[key][0]:
                raise ValueError(f"shape mismatch: {key}")
    if not expected <= seen:
        raise ValueError("base missing overlay targets")
    dest.mkdir(parents=True)
    for item in base.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, dest / item.name)
    for shard in shards:
        tensors, metadata = read_bf16(shard)
        modified = expected & set(tensors)
        if not modified:
            shutil.copy2(shard, dest / shard.name)
            continue
        for key in modified:
            tensors[key] = bf16_bytes(bf16_array(*tensors[key]) + bf16_array(*delta[key]))
        # Preserve scalar/vector base tensors as well as matrices without re-encoding them.
        write_bf16(dest / shard.name, tensors, metadata=metadata)
    cc.write_atomic(dest / "tsuki_merge.receipt.json", json.dumps({
        "delta_sha256": cc.sha256_file(Path(delta_path)), "tensor_count": 80,
        "shards": {s.name: cc.sha256_file(dest / s.name) for s in shards}}, indent=2).encode())
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--delta", required=True)
    p.add_argument("--merged", required=True)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--output", default="tsuki-export")
    p.add_argument("--llama-dir", default="/mnt/raid0/llm/llama.cpp-experimental")
    p.add_argument("--reference-gguf", default="PINNED-BASE.gguf")
    p.add_argument("--heldout-file", default="FROZEN-HELDOUT.txt")
    p.add_argument("--eval-driver", default=str(HERE / "tsuki_local_eval.py"))
    p.add_argument("--task-manifest", default=str(HERE / "tsuki_task_manifest.json"))
    a = p.parse_args(argv)
    config = json.loads((Path(a.base) / "config.json").read_text())
    types = config.get("text_config", config)["layer_types"]
    plan = build_plan(a.base, a.delta, a.merged, a.output, types, llama_dir=a.llama_dir,
                      reference_gguf=a.reference_gguf, heldout_file=a.heldout_file,
                      eval_driver=a.eval_driver, task_manifest=a.task_manifest)
    if a.merge:
        merge_bf16(a.base, a.delta, a.merged, types)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
