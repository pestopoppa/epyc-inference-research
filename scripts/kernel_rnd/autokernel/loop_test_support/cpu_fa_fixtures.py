"""Shared cpu fa fixtures."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from ..loop import cpu_fa_reference as fa


def _write_capture_fixture(root, cases):
    import hashlib

    from ..loop.cpu_fa_verifier_record import PROPOSITION, SCHEMA, canonical
    root.mkdir(exist_ok=True)
    (root / "prompt.txt").write_bytes(b"synthetic fixture prompt\n")
    (root / "recipe.json").write_bytes(b'{"mode":"synthetic_fixture"}\n')
    capture_source = root / "capture-src"
    for name in ("src/models/deepseek41.cpp", "src/models/deepseek4-fa-mask-capture.h", "ggml/src/ggml-cpu/ops.cpp"):
        path = capture_source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic capture source\n")
    capture_image = root / "capture-lib.bin"
    capture_image.write_bytes(b"synthetic capture build\n")
    env = {"LD_LIBRARY_PATH": "/synthetic/fixture"}
    manifest = {"schema": "epyc.autokernel.ds41_fa_capture.v1", "architecture": "deepseek41",
                "capture_contract": "ds41_real_mask_n2_5_v1", "source_commit": "a" * 40,
                "model": "/engineering-fixture.gguf", "model_sha256": "b" * 64,
                "recipe_sha256": hashlib.sha256((root / "recipe.json").read_bytes()).hexdigest(),
                "prompt_sha256": hashlib.sha256((root / "prompt.txt").read_bytes()).hexdigest(),
                "run_id": "engineering-fixture", "started_at": "2026-10-07T00:00:00Z",
                "verifier_schema": SCHEMA, "evidence_mode": "synthetic_source_control",
                "decided_proposition": "Synthetic source-conformance fixture only: " + PROPOSITION,
                "source_root": str(capture_source.resolve()), "launch_env": env,
                "launch_env_sha256": hashlib.sha256(canonical(env)).hexdigest(),
                "binary_sha256": hashlib.sha256(capture_image.read_bytes()).hexdigest(),
                "libllama_sha256": hashlib.sha256(capture_image.read_bytes()).hexdigest(),
                "capture_sources": {name: hashlib.sha256((capture_source / name).read_bytes()).hexdigest()
                    for name in ("src/models/deepseek41.cpp", "src/models/deepseek4-fa-mask-capture.h", "ggml/src/ggml-cpu/ops.cpp")},
                "build_images": {str(capture_image.resolve()): hashlib.sha256(capture_image.read_bytes()).hexdigest()}}
    (root / "capture-manifest.json").write_text(json.dumps(manifest))
    for case in cases:
        data = b"\x00" * (case.kv * case.nb * 2)
        fa.real_mask_path(root, case).write_bytes(data)
        digest = 0xcbf29ce484222325
        for byte in data:
            digest = ((digest ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
        metadata = {key: manifest[key] for key in
                    ("source_commit", "model", "model_sha256", "run_id", "recipe_sha256", "prompt_sha256")}
        metadata.update(schema="epyc.autokernel.ds41_fa_mask.v1", type="f16", byte_order="little",
                        layout="token_kv", ne=[case.kv, case.nb, 1, 1], hsk=case.hsk, hsv=case.hsv,
                        n_q_heads=case.n_q_heads, n_kv_heads=case.n_kv_heads, mask_kind="raw_plus_compressed_top_k",
                        mask_hash_algorithm="fnv1a64", mask_bytes=len(data), mask_hash=f"{digest:016x}",
                        captured_at=manifest["started_at"], original_ne=[case.kv, case.nb, 1, 1],
                        original_nb=[2, case.kv*2, case.kv*case.nb*2, case.kv*case.nb*2],
                        slice={"row_start": 0, "row_count": case.nb, "head_index": 0, "stream_index": 0},
                        layer=0, compressed_ratio=1)
        (root / f"{case.name}.mask.json").write_text(json.dumps(metadata))


def _probe_text(case, threads, *, lib, digests=None, rows=None, input_hash="0" * 16,
                reps=fa.REPS):
    head = (f"{fa.MARKER} {case.hsk} {case.hsv} {case.n_kv_heads} {case.gqa} {case.kv} "
            f"{case.nb} {int(case.sinks)} {case.mask} {case.layout} {threads} {reps} {fa.SEED}")
    n_rows = case.nb * case.n_q_heads
    digests = digests or ["a" * 16] * reps
    rows = rows or [f"{i:016x}" for i in range(n_rows)]
    return "\n".join([head, f"L {lib}", f"I {input_hash}",
                      *(f"D {i} {d}" for i, d in enumerate(digests)),
                      *(f"R {i} {r}" for i, r in enumerate(rows))]) + "\n"


SMALL = fa.FaCase("tiny", 64, 64, 2, 3, 128, 2)


def _builds(tmp_path):
    builds = {}
    for role in ("anchor", "candidate"):
        bin_dir = tmp_path / role / "bin"
        bin_dir.mkdir(parents=True)
        for name in ("libggml.so", "libggml-base.so", "libggml-cpu.so"):
            (bin_dir / name).write_text("")
        builds[role] = tmp_path / role
    source = tmp_path / "src"
    (source / "ggml/include").mkdir(parents=True)
    (source / "ggml/include/ggml.h").write_text("")
    return builds, source


def _recipe(prefix=("taskset", "-c", "0-47"), split="0"):
    return SimpleNamespace(launch_env={"GGML_FA_SPLIT_KV": split, "LD_LIBRARY_PATH": "/x"},
                           topology_prefix=prefix, template=SimpleNamespace(threads=48))


def _fake_runner(builds, calls, *, cases=(SMALL,), diverge_on=None, capture_dir=None):
    def run(argv, **kwargs):
        calls.append((argv, kwargs.get("env")))
        if argv[0] == "c++":
            Path(argv[argv.index("-o") + 1]).write_bytes(b"synthetic injected compiler output")
            return subprocess.CompletedProcess(argv, 0, "", "")
        binary = next(a for a in argv if "fa-reference-probe-" in a)
        role = binary.rsplit("-", 1)[1]
        positional = argv[argv.index(binary):argv.index(binary) + 13]
        team = int(positional[10])
        case = next(c for c in cases
                    if fa.probe_argv(Path(binary), c, team,
                                     mask_file=fa.real_mask_path(capture_dir, c)
                                     if c.mask == "captured" else None)[1:] ==
                    argv[argv.index(binary) + 1:])
        digest = "a" * 16
        if role == "candidate" and diverge_on and diverge_on(case, kwargs["env"]):
            digest = "b" * 16
        out = _probe_text(case, team, lib=builds[role] / "bin/libggml-cpu.so",
                          digests=[digest] * fa.REPS)
        return subprocess.CompletedProcess(argv, 0, out, "")
    return run
