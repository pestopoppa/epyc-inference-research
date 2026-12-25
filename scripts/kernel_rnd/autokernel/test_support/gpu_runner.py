"""Synthetic builds and subprocess output for GPU runner tests."""

import json
from pathlib import Path


def fake_build(root: Path, *, rocwmma: str, mfma: str, graphs: str = "ON") -> Path:
    build = root / f"build-{rocwmma}-{mfma}"
    bindir = build / "bin"
    bindir.mkdir(parents=True)
    (build / "CMakeCache.txt").write_text(
        f"GGML_HIP_ROCWMMA_FATTN:BOOL={rocwmma}\n"
        f"GGML_HIP_MMQ_MFMA:BOOL={mfma}\n"
        f"GGML_HIP_GRAPHS:BOOL={graphs}\n", encoding="utf-8")
    binary = bindir / "llama-bench"
    binary.write_bytes(b"sealed-binary")
    binary.chmod(0o755)
    (bindir / "libggml-hip.so").write_bytes(b"sealed-hip-dso")
    return build


class FakeBenchProcess:
    pid = 991

    def __init__(self, stdout: str, *, running_polls: int = 1):
        self._stdout = stdout
        self._running_polls = running_polls
        self._polls = 0
        self.returncode = 0
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        self._polls += 1
        return None if self._polls <= self._running_polls else self.returncode

    def communicate(self, timeout):
        self.returncode = 0
        return self._stdout, ""

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout):
        self.waited = True
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def bench_row(samples: list[float]) -> str:
    count = len(samples)
    samples_ns = [max(1, round(512e9 / value)) for value in samples]
    input_hashes = [f"{index + 1:016x}" for index in range(count)]
    output_hashes = [f"{index + 101:016x}" for index in range(count)]
    payload = json.dumps({
        "backends": "ROCm", "gpu_info": "AMD Instinct MI210",
        "build_commit": "0db32c0", "n_prompt": 512, "n_gen": 0,
        "flash_attn": 1, "n_threads": 8, "n_batch": 512, "n_ubatch": 512,
        "use_mmap": True, "no_op_offload": 0, "split_mode": "layer",
        "no_kv_offload": False, "poll": 50, "avg_ns": sum(samples_ns) // count,
        "samples_ns": samples_ns, "avg_ts": "__AVG_TS__", "samples_ts": samples,
        "autokernel_hardened": True,
        "autokernel_output_invariant": True,
        "autokernel_hybrid_ab_complete": True,
        "autokernel_thread_set_stable": True,
        "autokernel_escape_checks_complete": True,
        "autokernel_input_working_set_bytes": 4096 * count,
        "autokernel_input_hashes": ",".join(input_hashes),
        "autokernel_input_addresses": ",".join(
            f"0x{2 * index + 1:x}/0x{2 * index + 2:x}" for index in range(count)),
        "autokernel_context_addresses": ",".join(
            f"0x{2 * count + 2 * index + 1:x}/0x{2 * count + 2 * index + 2:x}"
            for index in range(count)),
        "autokernel_output_hashes": ",".join(
            f"{value}/{value}" for value in output_hashes),
        "autokernel_unsynchronized_samples_ns": ",".join(
            str(max(1, round(512e9 / value))) for value in samples),
        "autokernel_thread_set_hashes": ",".join(
            ["00000000000000aa/00000000000000aa/"
             "00000000000000aa/00000000000000aa"] * count),
        "autokernel_device_sync_mode": "hip_full_device",
    })
    return payload.replace('"__AVG_TS__"', f"{sum(samples) / count:.6f}") + "\n"
