"""Shared fixtures extracted from test_workload_contract.py (no test-to-test imports)."""
import struct
import unittest
from pathlib import Path

from autokernel.controller import workload_contract as wc


def _write_gguf(path: Path, *, architecture: str, n_embd: int,
                tensors: dict[int, int]) -> Path:
    """A minimal but real GGUF header: metadata KVs then the tensor table."""
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", sum(tensors.values()))
    out += struct.pack("<Q", 2)

    def kv_string(key: str, value: str) -> bytes:
        blob = struct.pack("<Q", len(key)) + key.encode()
        blob += struct.pack("<I", 8)
        blob += struct.pack("<Q", len(value)) + value.encode()
        return blob

    def kv_uint32(key: str, value: int) -> bytes:
        blob = struct.pack("<Q", len(key)) + key.encode()
        blob += struct.pack("<I", 4) + struct.pack("<I", value)
        return blob

    out += kv_string("general.architecture", architecture)
    out += kv_uint32(f"{architecture}.embedding_length", n_embd)

    index = 0
    for type_id, count in tensors.items():
        for _ in range(count):
            name = f"blk.{index}.weight".encode()
            index += 1
            out += struct.pack("<Q", len(name)) + name
            out += struct.pack("<I", 1) + struct.pack("<Q", 4096)
            out += struct.pack("<I", type_id) + struct.pack("<Q", 0)

    path.write_bytes(bytes(out))
    return path


Q4_K, Q6_K, Q5_0, Q4_1, Q8_0, F32, F16 = 12, 14, 6, 3, 8, 0, 1


def _census(tmp: Path, name: str, *, architecture: str = "qwen35",
            n_embd: int = 5120, tensors: dict[int, int]) -> "wc.WorkloadCensus":
    """A censused fixture model. The default shape is production's own
    (Qwen3.8-27B-Q8_0: arch qwen35, n_embd 5120), so the family checks below run
    against a FIXTURE reference and never depend on the real 29 GB file."""
    return wc.read_census(_write_gguf(Path(tmp) / name, architecture=architecture,
                                      n_embd=n_embd, tensors=tensors))


def _production(tmp: Path) -> "wc.WorkloadCensus":
    """The declared production model's shape, as a fixture: Q8_0-dominant, 5120."""
    return _census(tmp, "Qwen3.8-27B-Q8_0.gguf", tensors={Q8_0: 506, F32: 360})

__all__ = ['F16', 'F32', 'Path', 'Q4_1', 'Q4_K', 'Q5_0', 'Q6_K', 'Q8_0', '_census', '_production', '_write_gguf', 'struct', 'unittest', 'wc']
