"""Read GGUF tensor descriptors before launch. Exit 1 requires an f16-KV KLD gate."""

import argparse
import json
from pathlib import Path
import re

BIAS = "blk.0.attn_k.bias"


def requires_kld(tensor_names, ctk):
    return bool(re.fullmatch(r"q4_[01]|q5_\w+", ctk.lower())) and BIAS in tensor_names


def shards(path):
    match = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    count = int(match[2])
    if not count:
        raise ValueError("Invalid GGUF shard count")
    return [path.with_name(f"{match[1]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", type=Path, required=True)
    parser.add_argument("-ctk", "--cache-type-k", default="f16")
    parser.add_argument(
        "-ctv", "--cache-type-v", help="Accepted for launch parity. Only K is gated."
    )
    args = parser.parse_args(argv)
    from gguf import GGUFReader

    names = {t.name for path in shards(args.model) for t in GGUFReader(str(path), "r").tensors}
    gate = requires_kld(names, args.cache_type_k)
    print(
        json.dumps(
            dict(
                model=str(args.model),
                ctk=args.cache_type_k,
                biased=BIAS in names,
                requires_f16_kv_kld=gate,
                warning=f"{BIAS} with low-bit K: require KLD against f16 KV before promotion"
                if gate
                else None,
            )
        )
    )
    return int(gate)


if __name__ == "__main__":
    raise SystemExit(main())
