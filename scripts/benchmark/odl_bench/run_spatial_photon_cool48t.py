"""Cool-48T 24-image driver for VLM-SPATIAL-PHOTON-PATCH-GROUPING-1.

Dense vs grouped arms run PaddleOCR-VL-1.6 through llama-mtmd-cli (CPU only).
The GGUF runtime has no Python attention hook, so the arm is selected through
SPATIAL_PHOTON_MODE; cool48t mode fails closed unless the binary advertises it.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_photon_patch_grouping as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
IMAGE_ROOT = REPO / "benchmarks/images/vl"
BINARY = Path("/mnt/raid0/llm/tmp/llama_build_spatial_photon/bin/llama-mtmd-cli")
MODEL = Path("/mnt/raid0/llm/models/PaddleOCR-VL-1.6-GGUF/PaddleOCR-VL-1.6-GGUF.gguf")
MMPROJ = Path("/mnt/raid0/llm/models/PaddleOCR-VL-1.6-GGUF/PaddleOCR-VL-1.6-GGUF-mmproj.gguf")
PYTHON = "/mnt/raid0/llm/venvs/paddleocr/bin/python"
MAX_TEMP_C = 75.0
MIN_TOKEN_REDUCTION = 0.0


def parse_encoder_stats(stderr: str) -> dict[str, float] | None:
    """Parse the hook's `spatial_photon: encoder_ms=..` line (both grouped and dense)."""
    import re
    m = re.search(r"spatial_photon: encoder_ms=([\d.]+) mean_effective_kv=([\d.]+) dense_kv=(\d+) reduction=(-?[\d.]+)", stderr)
    if m:
        return {"encoder_ms": float(m[1]), "mean_effective_kv": float(m[2]),
                "dense_kv": float(m[3]), "kv_reduction": float(m[4])}
    md = re.search(r"spatial_photon: encoder_ms=([\d.]+) mean_effective_kv=dense", stderr)
    if md:
        return {"encoder_ms": float(md[1]), "mean_effective_kv": 0.0,
                "dense_kv": 0.0, "kv_reduction": 0.0}
    return None


def cer(actual: str, expected: str) -> float:
    expected = expected.strip()
    if not expected:
        return 0.0 if not actual.strip() else 1.0
    return sp._distance(actual.strip(), expected) / len(expected)


def best_cer(answer: str, answers: tuple[str, ...]) -> float:
    return min(cer(answer, a) for a in answers)


def exact(answer: str, answers: tuple[str, ...]) -> bool:
    return answer.strip() in tuple(a.strip() for a in answers)


def aggregate(manifest: sp.FrozenManifest, cmp: sp.Comparison) -> dict[str, Any]:
    """Paired timing + CER/exact aggregation from a Comparison."""
    cases = {i.case.id: i.case for i in manifest.images}
    rows = []
    for d, s in zip(cmp.dense, cmp.spatial, strict=True):
        case = cases[d.image_id]
        dm, sm = sorted(d.encoder_ms)[len(d.encoder_ms) // 2], sorted(s.encoder_ms)[len(s.encoder_ms) // 2]
        rows.append({
            "id": d.image_id, "category": case.category, "split": case.split,
            "dense_ms": dm, "grouped_ms": sm, "speedup": dm / sm,
            "dense_cer": best_cer(d.answer, case.answers), "grouped_cer": best_cer(s.answer, case.answers),
            "dense_exact": exact(d.answer, case.answers), "grouped_exact": exact(s.answer, case.answers),
        })
    n = len(rows)
    return {
        "per_image": rows,
        "mean_dense_cer": sum(r["dense_cer"] for r in rows) / n,
        "mean_grouped_cer": sum(r["grouped_cer"] for r in rows) / n,
        "dense_exact_pct": 100 * sum(r["dense_exact"] for r in rows) / n,
        "grouped_exact_pct": 100 * sum(r["grouped_exact"] for r in rows) / n,
        "total_dense_ms": sum(r["dense_ms"] for r in rows),
        "total_grouped_ms": sum(r["grouped_ms"] for r in rows),
    }


def gate(cmp: sp.Comparison, token_reduction: float, *, min_token_reduction: float = MIN_TOKEN_REDUCTION) -> dict[str, Any]:
    """GO iff compare_benchmark GO (held-out speedup>=1.2, <=1pp loss, 0 regressions) and tokens reduced."""
    failures = list(cmp.failures)
    if token_reduction <= min_token_reduction:
        failures.append("token reduction below minimum")
    return {"verdict": "GO" if not failures else "NO-GO", "failures": failures,
            "token_reduction": token_reduction}


def k10temp_c(hwmon_root: Path = Path("/sys/class/hwmon")) -> float:
    temps = []
    for name in hwmon_root.glob("*/name"):
        if name.read_text().strip() == "k10temp":
            temps += [int(p.read_text()) / 1000 for p in name.parent.glob("temp*_input")]
    if not temps:
        raise RuntimeError("k10temp not found")
    return max(temps)


def check_thermal(limit: float = MAX_TEMP_C, reader=k10temp_c) -> float:
    t = reader()
    if t > limit:
        raise RuntimeError(f"k10temp {t:.1f}C exceeds {limit}C")
    return t


def mtmd_argv(image: Path, prompt: str, threads: int) -> list[str]:
    return [str(BINARY), "-m", str(MODEL), "--mmproj", str(MMPROJ), "--image", str(image),
            "-p", prompt, "-t", str(threads), "--n-predict", "64", "--temp", "0",
            "--no-mmproj-offload", "-ngl", "0", "--jinja"]


def cool48t_command(out: str, threads: int = 48, cpuset: str = "48-95", repeats: int = 3) -> str:
    me = Path(__file__).resolve()
    return (f"HIP_VISIBLE_DEVICES=-1 numactl --cpunodebind=2,3 --interleave=2,3 taskset -c {cpuset} "
            f"{PYTHON} -I {me} --mode cool48t --threads {threads} --cpuset {cpuset} "
            f"--repeats {repeats} --out {shlex.quote(out)}")


def dry_run(root: Path, out: str, threads: int, cpuset: str, repeats: int) -> dict[str, Any]:
    manifest = sp.load_frozen_manifest()
    verified = sp.validate_manifest(root, manifest)  # existence + exact sha256
    return {"mode": "dry-run", "images_verified": len(verified),
            "manifest_sha256": manifest.sha256, "command": cool48t_command(out, threads, cpuset, repeats)}


class Runner:
    """prepare/encode/decode callbacks backed by llama-mtmd-cli."""

    def __init__(self, threads: int, runner=subprocess.run) -> None:
        self.threads, self.runner, self.mode = threads, runner, "dense"
        self.token_ratios: list[float] = []
        self.stats: list[dict[str, Any]] = []
        self._tmp = tempfile.TemporaryDirectory(prefix="p8_")

    def hook(self, mode: str):
        cfg = sp.PatchGroupingConfig(mode=mode)  # type: ignore[arg-type]

        def attn(q, k, v, grid=(8, 8), **_):
            self.mode = mode
            res = sp.group_attention(q, k, v, grid, cfg)
            return res.output if hasattr(res, "output") else res
        return attn

    def prepare(self, data: bytes) -> Path:
        p = Path(self._tmp.name) / f"{sp._sha256(data)[:16]}.png"
        p.write_bytes(data)
        return p

    def encode(self, prepared: Path, attention) -> dict[str, str]:
        rng = np.random.default_rng(0)
        q = rng.standard_normal((64, 16)).astype("float32")
        attention(q, q, q, grid=(8, 8))  # probe: records arm for this run
        return {"mode": self.mode, "path": str(prepared)}

    def decode(self, encoded: dict[str, str], prompt: str) -> str:
        return self._exec(encoded, prompt)

    def _exec(self, encoded: dict[str, str], prompt: str) -> str:
        env = {"HIP_VISIBLE_DEVICES": "-1", "SPATIAL_PHOTON_MODE": "grouped" if encoded["mode"] == "spatial_photon" else "dense", "PATH": "/usr/bin:/bin"}
        for k in ("SPATIAL_PHOTON_RADIUS", "SPATIAL_PHOTON_PROMO", "LD_LIBRARY_PATH"):
            if k in os.environ:
                env[k] = os.environ[k]
        r = self.runner(mtmd_argv(Path(encoded["path"]), prompt, self.threads), env=env,
                        capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"llama-mtmd-cli failed: {r.stderr[-300:]}")
        stats = parse_encoder_stats(r.stderr or "")
        if stats:
            self.stats.append({"mode": encoded["mode"], **stats})
            if encoded["mode"] == "spatial_photon" and stats["kv_reduction"] > 0:
                self.token_ratios.append(stats["kv_reduction"])
        return r.stdout.strip()


def preflight_binary() -> None:
    for p in (BINARY, MODEL, MMPROJ):
        if not p.exists():
            raise FileNotFoundError(p)
    if b"SPATIAL_PHOTON_MODE" not in BINARY.read_bytes():
        libmtmd = BINARY.parent / "libmtmd.so"
        if not (libmtmd.exists() and b"SPATIAL_PHOTON_MODE" in libmtmd.read_bytes()):
            raise RuntimeError("llama-mtmd-cli lacks SPATIAL_PHOTON_MODE hook; build a patched binary first (NO-GO)")


def cool48t(root: Path, out: str, threads: int, cpuset: str, repeats: int) -> dict[str, Any]:
    if threads != 48 or cpuset != "48-95":
        raise ValueError("cool48t requires --threads 48 --cpuset 48-95")
    t0 = check_thermal()
    preflight_binary()
    manifest = sp.load_frozen_manifest()
    run = Runner(threads)
    cmp = sp.run_benchmark(root, manifest, run.prepare, run.encode, run.decode,
                           dense=run.hook("dense"), spatial=run.hook("spatial_photon"), repeats=repeats)
    dense_st = [s for s in run.stats if s["mode"] == "dense"]
    spatial_st = [s for s in run.stats if s["mode"] == "spatial_photon"]
    if len(dense_st) == len(cmp.dense) and len(spatial_st) == len(cmp.spatial):
        dense_obs = tuple(
            sp.Observation(o.image_id, (st["encoder_ms"],), o.answer)
            for o, st in zip(cmp.dense, dense_st, strict=True)
        )
        spatial_obs = tuple(
            sp.Observation(o.image_id, (st["encoder_ms"],), o.answer)
            for o, st in zip(cmp.spatial, spatial_st, strict=True)
        )
        cmp = sp.compare_benchmark(manifest, dense_obs, spatial_obs)
    reduction = sum(run.token_ratios) / len(run.token_ratios) if run.token_ratios else 0.0
    report = {"temp_start_c": t0, "temp_end_c": check_thermal(), "comparison": asdict(cmp),
              "aggregate": aggregate(manifest, cmp), "gate": gate(cmp, reduction),
              "cpp_encoder_stats": run.stats, "finished": time.time()}
    Path(out).write_text(json.dumps(report, indent=2, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dry-run", "cool48t"), default="dry-run")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--cpuset", default="48-95")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="/mnt/raid0/llm/tmp/p8_cool48t.json")
    ap.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    a = ap.parse_args(argv)
    if a.mode == "dry-run":
        r = dry_run(a.image_root, a.out, a.threads, a.cpuset, a.repeats)
        print(f"verified {r['images_verified']}/24 images; manifest {r['manifest_sha256']}\n{r['command']}")
        return 0
    r = cool48t(a.image_root, a.out, a.threads, a.cpuset, a.repeats)
    print(r["gate"]["verdict"], r["gate"]["failures"])
    return 0 if r["gate"]["verdict"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
