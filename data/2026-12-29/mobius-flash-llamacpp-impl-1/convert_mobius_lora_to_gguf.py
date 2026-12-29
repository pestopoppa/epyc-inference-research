#!/usr/bin/env python3
"""Convert the MOBIUS-1 Flash Arm C decision adapter to F16 GGUF."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open

from convert_mobius_flash_to_gguf import ARCH, PROJECTIONS, ROOT, gguf, tile_heads, write

SOURCE = Path("/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=SOURCE)
    parser.add_argument("--outfile", type=Path, default=ROOT / "gguf/mobius-1-flash-dm-v5-lora-f16.gguf")
    args = parser.parse_args()
    config = json.loads((args.source / "adapter_config.json").read_text())
    w = gguf.GGUFWriter(args.outfile, ARCH)
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_name(config["name"])
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(config["alpha"]))
    with safe_open(args.source / "adapter.safetensors", framework="pt") as f:
        projections = sorted({key.rsplit(".", 1)[0] for key in f.keys()})
        if len(projections) != config["projection_count"] or len(f.keys()) != 2 * len(projections):
            raise ValueError("Unexpected LoRA projection count")
        for key in projections:
            layer, projection = key.removeprefix("text.layers.").split(".", 1)
            name = PROJECTIONS[projection]
            for factor in ("lora_a", "lora_b"):
                x = f.get_tensor(f"{key}.{factor}")
                if x.ndim != 2 or x.shape[0 if factor == "lora_a" else 1] != config["rank"]:
                    raise ValueError(f"Unexpected rank for {key}.{factor}")
                x = tile_heads(name, x, factor)
                w.add_tensor(f"blk.{layer}.{name}.weight.{factor}", x.half().numpy())
    write(w, args.outfile, 496)


if __name__ == "__main__":
    main()
