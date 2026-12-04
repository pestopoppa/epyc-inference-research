#!/usr/bin/env python3
"""CPU-only checks of the CMake AOT key recipe; does not execute CMake or HIP."""
import hashlib
from pathlib import Path
import re
import tempfile

ROOT = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-p6-fa4-20261204")
CMAKE = ROOT / "ggml/src/ggml-hip/CMakeLists.txt"


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def cache_key(variables, config, hip="6.2.4", rocm="6.2.4"):
    # Use the production variable selector, so missing arch/flag fields fail below.
    source = CMAKE.read_text()
    selector = re.search(r'if \(GGML_HIP_FA_AOT_VAR MATCHES "([^"]+)"', source)[1]
    identity = "schema=1\nartifact_arch=gfx90a\nhip=" + hip + "\n"
    for name, value in sorted(variables.items()):
        if re.search(selector, name) and not name.startswith("GGML_HIP_FA_AOT_"):
            identity += name + "=" + value + "\n"
    identity += "rocm=" + rocm + "\n"
    config_identity = "".join(name + "=" + sha(text) + "\n" for name, text in sorted(config.items()))
    return sha(identity + "config=" + sha(config_identity) + "\n")


def test_split_budget():
    source = (ROOT / "ggml/src/ggml-cuda/fattn.cu").read_text()
    assert 'std::min<int64_t>(128, (K->ne[1] / nthreads) / min_tiles)' in source
    assert '(device.nsm + base - 1) / base' in source
    checked = 0
    for nsm in (60, 104, 120):
        for threads in (128, 256):
            for kv in (512, 513, 768, 1024, 4096, 32768, 131072):
                for base in (1, 2, 8, 32, 64, 104, 128, 256):
                    min_tiles = (256 + threads - 1) // threads
                    limit = min(128, (kv // threads) // min_tiles)
                    splits = max(1, min(limit, (nsm + base - 1) // base))
                    assert 1 <= splits <= 128
                    # Match the producer's cyclic nthreads-token tile assignment.
                    for split in range(splits):
                        tokens = sum(min(threads, kv - start)
                                     for start in range(split * threads, kv, splits * threads))
                        assert tokens >= 256
                    if base <= nsm and limit * base >= nsm:
                        assert nsm <= base * splits < 2 * nsm
                    checked += 1
    print(f"PASS: {checked} split-budget cases, CU coverage and minimum per-split tokens")


def main():
    test_split_budget()
    variables = {"CMAKE_HIP_ARCHITECTURES": "gfx90a", "CMAKE_HIP_COMPILER_VERSION": "18.0",
                 "CMAKE_HIP_FLAGS": "-O3", "GGML_CUDA_FA": "ON",
                 "GGML_CUDA_FA_ALL_QUANTS": "OFF", "GGML_HIP_CK_FMHA_HD256": "ON"}
    config = {"fattn-instance.cu": "head_dim=128;quant=f16", "CMakeLists.txt": CMAKE.read_text()}
    baseline = cache_key(variables, config)
    assert baseline == cache_key(dict(reversed(list(variables.items()))), config)
    cases = [("CMAKE_HIP_ARCHITECTURES", "gfx942"), ("GPU_TARGETS", "gfx942"),
             ("AMDGPU_TARGETS", "gfx942"), ("GGML_CUDA_FA", "OFF"),
             ("GGML_CUDA_FA_ALL_QUANTS", "ON"), ("GGML_HIP_CK_FMHA_HD256", "OFF"),
             ("CMAKE_HIP_FLAGS", "-O2"), ("CMAKE_HIP_COMPILER_VERSION", "19.0")]
    for name, value in cases:
        assert baseline != cache_key(dict(variables, **{name: value}), config), name
    assert baseline != cache_key(variables, config, hip="6.3.0")
    assert baseline != cache_key(variables, config, rocm="6.3.0")
    for shape in ("head_dim=256;quant=f16", "head_dim=128;quant=q8_0"):
        assert baseline != cache_key(variables, dict(config, **{"fattn-instance.cu": shape}))
    source = CMAKE.read_text()
    assert 'string(SHA256 GGML_HIP_FA_AOT_CACHE_KEY "${GGML_HIP_FA_AOT_IDENTITY}")' in source
    assert 'target_compile_definitions(ggml-hip PRIVATE "GGML_HIP_FA_AOT_CACHE_KEY=' in source
    assert 'NOT GGML_HIP_FA_AOT_OLD_KEY STREQUAL GGML_HIP_FA_AOT_CACHE_KEY' in source
    with tempfile.TemporaryDirectory() as directory:
        stamp = Path(directory) / "fa-aot-cache.key"
        stamp.write_text(baseline)
        assert stamp.read_text() == cache_key(variables, config)
        changed = cache_key(dict(variables, CMAKE_HIP_ARCHITECTURES="gfx942"), config)
        assert stamp.read_text() != changed
        stamp.write_text(changed)
        assert stamp.read_text() == changed
    print("PASS: stable key; arch, HIP/ROCm/compiler, FA/CK flags, head dimension and quant changes invalidate")
    print("PASS: stamp miss/update model and production compile-definition wiring (CMake not executed)")


if __name__ == "__main__":
    main()
