#!/usr/bin/env python3
"""VL-ENCODER-PREFILL-A3 (MI210): Qwen3-VL-30B-A3B vision-encoder prefill baseline.

The unrun VL half of A3 (model-evaluation-queue.md, track
meq-carve-fable5-window2-findings-05c-mi210-lever-category-matrix). Measures vision
encoding separately from decoder prompt processing with llama-mtmd-cli, using the
native libmtmd "image slice encoded in ... ms" / "image decoded ... in ... ms" timing
strings plus llama_perf prompt-eval / eval lines. Binds binary + model provenance and
samples GPU residency (rocm-smi) during every run.

Projector is F16 only: this baseline does NOT establish a Q8-vs-bf16 projector crossover.

Usage:
  vl_encoder_prefill_a3_mi210.py --dry-run     # paths, sha, commands, images; no GPU
  vl_encoder_prefill_a3_mi210.py               # re-execs itself under region-lock
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
LOCK_ARGV = [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"]
BIN_DIR = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin"
MDIR = Path("/mnt/raid0/llm/models/lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF")
MODEL = MDIR / "Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf"
MMPROJ = MDIR / "mmproj-Qwen3-VL-30B-A3B-Instruct-F16.gguf"
TMP = Path("/mnt/raid0/llm/tmp/vl-encoder-prefill-a3-20261203")
REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / "data/c26-campaign-20261130/VL-ENCODER-PREFILL-A3-MI210.json"
ENV = {"HIP_VISIBLE_DEVICES": "0"}
RESOLUTIONS = [256, 512, 1024, 1536]
PROMPT = "Describe this image in one sentence."
N_PREDICT = 32
# Knob arms: default vs flash-attn on vs larger ubatch (encoder prefill is compute-bound).
ARMS = {
    "default": [],
    "fa_on": ["-fa", "on"],
    "fa_on_ub2048": ["-fa", "on", "-b", "4096", "-ub", "2048"],
}
BASE = ["-ngl", "99", "-c", "16384", "--temp", "0", "--seed", "42", "-n", str(N_PREDICT),
        "--no-warmup", "--perf", "-lv", "4", "--log-colors", "off"]

RE_ENC = re.compile(r"(?:image slice encoded|mtmd batch encoding done) in\s+([\d.]+)\s*ms")
RE_DEC = re.compile(r"image decoded \(batch \d+/\d+\) in\s+([\d.]+)\s*ms")
RE_NTOK = re.compile(r"decoding image batch \d+/\d+, n_tokens_batch = (\d+)")
RE_PP = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")
RE_TG = re.compile(r"\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)")
RE_VRAM = re.compile(r"(\S+) (?:model |compute |KV )?buffer size\s*=\s*([\d.]+)\s*MiB")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_png(path: Path, n: int) -> None:
    """Deterministic RGB pattern (gradients + checker), pure zlib, no PIL."""
    rows = bytearray()
    for y in range(n):
        rows.append(0)
        for x in range(n):
            c = ((x // 32) ^ (y // 32)) & 1
            rows += bytes(((x * 255) // n, (y * 255) // n, 200 if c else 40))
    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def make_images() -> dict[int, dict]:
    TMP.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in RESOLUTIONS:
        p = TMP / f"a3_{n}x{n}.png"
        if not p.exists():
            write_png(p, n)
        out[n] = {"path": str(p), "sha256": sha256(p)}
    return out


def rocm_smi() -> dict:
    out = {}
    for a in (["--showclocks"], ["--showpower"], ["--showmeminfo", "vram"], ["--showuse"]):
        try:
            p = subprocess.run(["rocm-smi", *a, "--json"], capture_output=True, text=True,
                               timeout=30, check=False)
            out[a[0]] = json.loads(p.stdout) if p.stdout.strip().startswith("{") else p.stdout[-500:]
        except Exception as e:  # noqa: BLE001
            out[a[0]] = f"error: {e}"
    return out


class VramSampler(threading.Thread):
    def __init__(self, period: float = 0.5):
        super().__init__(daemon=True)
        self.period, self.stop, self.samples = period, threading.Event(), []

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                p = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--showpower", "--json"],
                                   capture_output=True, text=True, timeout=10, check=False)
                d = json.loads(p.stdout).get("card0", {})
                used = d.get("VRAM Total Used Memory (B)")
                pw = next((v for k, v in d.items() if "Power" in k), None)
                self.samples.append({"t": time.time(), "vram_used_b": int(used) if used else None,
                                     "power_w": pw})
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(self.period)


def command(bin_dir: str, image: str, arm: str) -> list[str]:
    return [str(Path(bin_dir) / "llama-mtmd-cli"), "-m", str(MODEL), "--mmproj", str(MMPROJ),
            "--image", image, "-p", PROMPT, *BASE, *ARMS[arm]]


def parse(log: str) -> dict:
    enc = [float(x) for x in RE_ENC.findall(log)]
    dec = [float(x) for x in RE_DEC.findall(log)]
    pp = RE_PP.search(log)
    tg = RE_TG.findall(log)
    tg_last = tg[-1] if tg else None
    ntok = [int(x) for x in RE_NTOK.findall(log)]
    bufs = {m[0]: float(m[1]) for m in RE_VRAM.findall(log)}
    r = {"encode_ms": sum(enc) if enc else None, "encode_slices": len(enc),
         "image_decode_ms": sum(dec) if dec else None,
         "prompt_eval_ms": float(pp.group(1)) if pp else None,
         "prompt_eval_tokens": int(pp.group(2)) if pp else None,
         "decode_ms": float(tg_last[0]) if tg_last else None,
         "decode_tokens": int(tg_last[1]) if tg_last else None,
         "image_tokens_reported": sum(ntok) if ntok else None, "buffers_mib": bufs}
    r["decode_tok_s"] = (r["decode_tokens"] / r["decode_ms"] * 1e3
                         if r["decode_ms"] and r["decode_tokens"] else None)
    return r


def run_one(bin_dir: str, image: str, arm: str, text_tokens: int | None) -> dict:
    s = VramSampler()
    s.start()
    t0 = time.perf_counter()
    p = subprocess.run(command(bin_dir, image, arm), capture_output=True, text=True, timeout=900,
                       check=False, env={**os.environ, **ENV})
    wall = time.perf_counter() - t0
    s.stop.set()
    s.join()
    log = p.stdout + "\n" + p.stderr
    r = parse(log)
    itok = r["image_tokens_reported"]
    if itok is None and r["prompt_eval_tokens"] and text_tokens is not None:
        itok = r["prompt_eval_tokens"] - text_tokens  # fallback: total minus text-only baseline
    r["image_tokens"] = itok
    r["encode_ms_per_image_token"] = r["encode_ms"] / itok if r["encode_ms"] and itok else None
    vr = [x["vram_used_b"] for x in s.samples if x["vram_used_b"]]
    r.update(rc=p.returncode, wall_s=wall, vram_peak_mib=max(vr) / 2**20 if vr else None,
             gpu_samples=len(s.samples), power_samples=[x["power_w"] for x in s.samples][:200],
             log_tail=log[-6000:] if p.returncode or r["encode_ms"] is None or r["prompt_eval_ms"] is None else None)
    return r


def text_only_tokens(bin_dir: str) -> int | None:
    """Text-only prompt-eval token count for the fallback image-token derivation."""
    cmd = [str(Path(bin_dir) / "llama-mtmd-cli"), "-m", str(MODEL), "--mmproj", str(MMPROJ),
           "-p", PROMPT, *BASE, "-n", "1"]  # later -n overrides
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False,
                       env={**os.environ, **ENV}, stdin=subprocess.DEVNULL)
    m = RE_PP.search(p.stdout + p.stderr)
    return int(m.group(2)) if m else None


def med(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summarize(runs: list[dict]) -> dict:
    cells: dict = {}
    for r in runs:
        cells.setdefault(f"{r['arm']}@{r['res']}", []).append(r)
    summ = {}
    for k, rs in cells.items():
        ok = [r for r in rs if r["rc"] == 0]
        enc = [r["encode_ms"] for r in ok]
        summ[k] = {"n_ok": len(ok), "n": len(rs), "encode_ms_med": med(enc),
                   "encode_ms_cv": (statistics.pstdev([e for e in enc if e]) / med(enc)
                                    if len([e for e in enc if e]) > 1 and med(enc) else None),
                   "image_tokens": med([r["image_tokens"] for r in ok]),
                   "ms_per_image_token_med": med([r["encode_ms_per_image_token"] for r in ok]),
                   "llm_prefill_ms_med": med([r["prompt_eval_ms"] for r in ok]),
                   "image_decode_ms_med": med([r["image_decode_ms"] for r in ok]),
                   "decode_tok_s_med": med([r["decode_tok_s"] for r in ok]),
                   "vram_peak_mib_max": max((r["vram_peak_mib"] or 0 for r in ok), default=None)}
    return summ


def verdict(summ: dict, reps: int) -> tuple[str, list[str]]:
    recs = []
    complete = all(v["n_ok"] >= reps and v["encode_ms_med"] is not None for v in summ.values())
    if not complete:
        return ("INCOMPLETE: not every arm x resolution cell has >= %d clean runs with a parsed "
                "encode timing" % reps), ["inspect log_tail of failed runs before filing"]
    for res in RESOLUTIONS:
        d = summ.get(f"default@{res}")
        for arm in ARMS:
            if arm == "default":
                continue
            a = summ.get(f"{arm}@{res}")
            if d and a and d["encode_ms_med"] and a["encode_ms_med"]:
                delta = (a["encode_ms_med"] / d["encode_ms_med"] - 1) * 100
                if abs(delta) >= 5:
                    recs.append(f"{arm} changes encode at {res}px by {delta:+.1f}% vs default")
    mpt = [summ[f"default@{r}"]["ms_per_image_token_med"] for r in RESOLUTIONS]
    if all(mpt) and mpt[-1] > 1.3 * mpt[0]:
        recs.append("ms/image-token grows with resolution: encoder attention is super-linear; "
                    "cap image resolution for latency-sensitive VL routes")
    recs.append("F16 projector only: Q8-vs-bf16 projector crossover remains untested (no Q8 mmproj)")
    return "BASELINE-RECORDED (diagnostic observation; no predeclared decision rule)", recs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", default=BIN_DIR)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.reps < 3:
        ap.error("--reps must be >= 3")
    arms = [a for a in args.arms.split(",") if a]
    if bad := [a for a in arms if a not in ARMS]:
        ap.error(f"unknown arms {bad}")
    cli = Path(args.bin_dir) / "llama-mtmd-cli"
    checks = {"llama-mtmd-cli": cli.is_file(), "libmtmd.so": (Path(args.bin_dir) / "libmtmd.so").exists(),
              "model": MODEL.is_file(), "mmproj": MMPROJ.is_file(), "region-lock": Path(LOCK).is_file()}
    images = make_images()
    if args.dry_run:
        print(json.dumps({"checks": checks, "images": images, "lock": LOCK_ARGV, "env": ENV,
                          "reps": args.reps, "arms": {a: ARMS[a] for a in arms},
                          "example_cmd": command(args.bin_dir, images[RESOLUTIONS[0]]["path"], arms[0]),
                          "n_runs": len(arms) * len(RESOLUTIONS) * args.reps,
                          "output": str(OUTPUT)}, indent=2))
        return 0 if all(checks.values()) else 2
    if not all(checks.values()):
        print(f"precondition failed: {checks}", file=sys.stderr)
        return 2
    if os.environ.get("VL_A3_LOCKED") != "1":
        return subprocess.call([*LOCK_ARGV, "--", "env", "VL_A3_LOCKED=1",
                                *(f"{k}={v}" for k, v in ENV.items()),
                                sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    prov = {"bin_dir": str(Path(args.bin_dir).resolve()), "llama_mtmd_cli_sha256": sha256(cli),
            "libmtmd_sha256": sha256((Path(args.bin_dir) / "libmtmd.so").resolve()),
            "model": str(MODEL), "model_sha256": sha256(MODEL),
            "mmproj": str(MMPROJ), "mmproj_sha256": sha256(MMPROJ), "images": images}
    rocm_pre = rocm_smi()
    ttok = text_only_tokens(args.bin_dir)
    runs = []
    # Rotate arm order per rep (ABBA-ish) to spread thermal drift across arms.
    for rep in range(args.reps):
        order = arms if rep % 2 == 0 else arms[::-1]
        for res in RESOLUTIONS:
            for arm in order:
                r = run_one(args.bin_dir, images[res]["path"], arm, ttok)
                r.update(arm=arm, res=res, rep=rep)
                runs.append(r)
                print(f"rep{rep} {arm}@{res}: rc={r['rc']} enc={r['encode_ms']} ms "
                      f"itok={r['image_tokens']} pp={r['prompt_eval_ms']} tg={r['decode_tok_s']}",
                      flush=True)
                if len(runs) == 1 and (r["encode_ms"] is None or r["prompt_eval_ms"] is None):
                    dbg = Path(OUTPUT).with_suffix(".cell1-parse-fail.log")
                    dbg.write_text(r.get("log_tail") or "")
                    sys.exit(f"FAIL-FAST: cell 1 parsed enc/pp=None (rc={r['rc']}); "
                             f"log tail -> {dbg}")
    summ = summarize(runs)
    v, recs = verdict(summ, args.reps)
    data = {"row": "VL-ENCODER-PREFILL-A3", "host_gpu": "MI210 (HIP_VISIBLE_DEVICES=0)",
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "lock": LOCK_ARGV, "env": ENV, "base_argv": BASE, "arms": {a: ARMS[a] for a in arms},
            "prompt": PROMPT, "reps": args.reps, "resolutions": RESOLUTIONS,
            "text_only_prompt_tokens": ttok, "provenance": prov,
            "rocm_smi_pre": rocm_pre, "rocm_smi_post": rocm_smi(),
            "summary": summ, "verdict": v, "recommendations": recs, "runs": runs,
            "caveat": "F16 mmproj only; no Q8-vs-bf16 projector crossover established."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, indent=2) + "\n")
    print(f"verdict: {v}\nwrote {OUTPUT}")
    return 0 if v.startswith("BASELINE") else 1


if __name__ == "__main__":
    sys.exit(main())
