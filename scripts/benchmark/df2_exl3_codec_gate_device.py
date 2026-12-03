#!/usr/bin/env python3
"""DF2-EXL3-CODEC-GATE-DEVICE: run the 44 real EXL3 blocks of the CPU gate through the gfx90a HIP kernel on MI210.

Row df2-exl3-codec-gate-device-r1-20261107. Same plan/seed/extraction as the CPU gate (job.py of
df2-exl3-codec-gate-real-blocks-r1-20261107, imported verbatim), same portable golden (scripts/kernel_rnd/exl3/fixtures.golden).

Per block, three device launches through claimed_run.py (physical mi210_0 claim, KFD residency sampling):
  dense   : the CPU-gate activations (3 tokens); gemv must be exact vs golden, gemv+mfma rel-L2 <= 0.003
  onehot0 : 64 one-hot tokens e_0..e_63   } gemv output bit-exact vs golden (fp32 bit patterns)
  onehot1 : 64 one-hot tokens e_64..e_127 } -> every column of the reconstructed operator checked on device
PASS iff all 44 blocks pass, hip_device_executed (in-window KFD residency per launch) and rocm-smi shows gfx90a.
FAIL on the first device/golden disagreement (finding). UNKNOWN on build/binding/claim/residency failure.

Stages:
  --stage build   (CPU only, no GPU) rebuild test_runtime from current sources with build.py (the 2026-11-01
                  binary is source-drifted, claimed_run.py refuses it); extract blocks + one-hot fixtures.
  --stage device  must run inside region-lock (the default 'all' stage re-execs itself under it).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RES = Path("/mnt/raid0/llm/epyc-inference-research")
CPU_GATE = Path("/mnt/raid0/llm/tmp/df2-exl3-gate-20261107")
HIPDIR = RES / "scripts/kernel_rnd/exl3_gfx90a"
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
MODEL = Path("/mnt/raid0/llm/models/turboderp/Qwen3.8-27B-exl3-4.00bpw")
REV = "113cf7ab958054860e43fb7f3063b1af19171095"
ROW = "df2-exl3-codec-gate-device-r1-20261107"
RECEIPT = RES / "data/c26-campaign-20261130/DF2-EXL3-CODEC-GATE-DEVICE.json"
ENVELOPE = 0.003
N_BLOCKS = 44


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def log(work: Path, rec: dict):
    rec = {"ts": now(), **rec}
    with open(work / "results.jsonl", "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec), flush=True)


def load_job(work: Path):
    """Import the CPU gate's job.py (plan/headers/build_block) with its root redirected to WORK."""
    os.environ["DF2_GATE_ROOT"] = str(work)
    spec = importlib.util.spec_from_file_location("df2_cpu_gate_job", CPU_GATE / "job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def uid_of(u):
    return f"{u[0].replace('model.language_model.', '').replace('.', '_')}_b{u[1]}_{u[2]}"


def onehot_variant(job, src: Path, dst: Path, lo: int):
    """Copy a block's canonical manifest/payload and write a fixture with 64 one-hot tokens + recomputed golden."""
    dst.mkdir(parents=True, exist_ok=True)
    for n in ("manifest.json", "source-receipt.json", "trellis.bin", "suh.bin", "svh.bin"):
        shutil.copy2(src / n, dst / n)
    manifest, payloads = job.load(dst / "manifest.json")
    payload = {"trellis.bin": (dst / "trellis.bin").read_bytes(), "suh.bin": (dst / "suh.bin").read_bytes(),
               "svh.bin": (dst / "svh.bin").read_bytes()}
    acts = [[1.0 if i == lo + t else 0.0 for i in range(128)] for t in range(64)]
    ref = job.gfx.golden(manifest, payload, acts)
    fx = json.loads((src / "fixture.json").read_text())
    fx.update(activations=acts, reference=ref,
              provenance=[{"path": "source-receipt.json", "sha256": sha_file(dst / "source-receipt.json")}])
    (dst / "fixture.json").write_bytes(job.canonical(fx))


def stage_build(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    out = work / "out"
    out.mkdir(exist_ok=True)
    job = load_job(work)
    # binding (fail-closed checker shipped with the CPU gate)
    rc = subprocess.run([sys.executable, "-I", str(CPU_GATE / "verify_exl3_target_binding.py"), str(MODEL), "--require-sha", "--no-hash-weights", "--json"],
                        capture_output=True, text=True)
    (out / "binding.log").write_text(rc.stdout + rc.stderr)
    if rc.returncode != 0 or (MODEL / "REVISION").read_text().strip() != REV:
        return log(work, {"unit_id": "00-binding", "verdict": "UNKNOWN", "rc": rc.returncode}) or 2
    log(work, {"unit_id": "00-binding", "verdict": "PASS"})
    # HIP rebuild (compile only, no GPU)
    b = work / "build"
    rc = subprocess.run([sys.executable, str(HIPDIR / "build.py"), "--output", str(b)], capture_output=True, text=True, timeout=3600)
    (out / "hip-build.log").write_text(rc.stdout + rc.stderr)
    log(work, {"unit_id": "01-hip-build", "rc": rc.returncode})
    if rc.returncode != 0:
        return 2
    # blocks: identical plan + extraction to the CPU gate; transformed sha must equal the CPU-gate golden
    H = job.headers()
    where, units = job.plan(H)
    if len(units) != N_BLOCKS:
        return log(work, {"unit_id": "02-plan", "verdict": "UNKNOWN", "n": len(units)}) or 2
    cpu_rows = {r["unit_id"]: r for r in map(json.loads, (CPU_GATE / "out/results.jsonl").read_text().splitlines())}
    plan = []
    for u in units:
        uid, K, tsha, _raw, _y, art = job.build_block(where, u)
        prev = cpu_rows.get(f"cpu:{uid}", {})
        if prev.get("artifact_sha256") not in (None, art):
            return log(work, {"unit_id": f"02-extract:{uid}", "verdict": "UNKNOWN", "error": "artifact drift vs CPU gate"}) or 2
        d = work / "blocks" / uid
        onehot_variant(job, d, work / "onehot" / f"{uid}.0", 0)
        onehot_variant(job, d, work / "onehot" / f"{uid}.1", 64)
        plan.append({"uid": uid, "K": K, "artifact_sha256": art, "transformed_fp16_sha256": tsha})
    (out / "PLAN.json").write_text(json.dumps(plan, indent=1))
    log(work, {"unit_id": "02-extract", "blocks": len(plan)})
    return 0


def rocm_smi(tag: str, work: Path) -> dict:
    cmd = ["rocm-smi", "-d", "0", "--showproductname", "--showuse", "--showmemuse", "--showpids", "--json"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (work / "out" / f"rocm-smi-{tag}.json").write_text(p.stdout + p.stderr)
    return {"rc": p.returncode, "gfx90a": "gfx90a" in p.stdout or "MI210" in p.stdout, "path": f"out/rocm-smi-{tag}.json"}


def claimed(work: Path, manifest: Path, out: Path, task_id: str) -> tuple[dict, list]:
    cmd = [sys.executable, str(HIPDIR / "claimed_run.py"), "--contract-root", str(RES), "--build", str(work / "build"),
           "--output", str(out), "--owner-run", "--holder", "inference", "--task-id", task_id, "--fixture", str(manifest)]
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(HIPDIR), timeout=900)
    (out.parent / f"{out.name}.driver.log").write_text(p.stdout + p.stderr)
    try:
        summ = json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        summ = {"returncode": p.returncode, "error": (p.stderr or p.stdout)[-400:]}
    rows = []
    if (out / "stdout.jsonl").exists():
        rows = [json.loads(x) for x in (out / "stdout.jsonl").read_text().splitlines() if x.startswith("{")]
    return summ, rows


def f32(p: Path):
    b = p.read_bytes()
    return list(struct.unpack(f"<{len(b) // 4}f", b))


def bits(v):
    return struct.pack(f"<{len(v)}f", *v)


def rel_l2(a, g):
    num = sum((x - y) ** 2 for x, y in zip(a, g))
    den = sum(y * y for y in g)
    return (num / den) ** 0.5 if den else (0.0 if num == 0 else float("inf"))


def golden_flat(fixture: Path):
    return [x for row in json.loads(fixture.read_text())["reference"]["operator_outputs"] for x in row]


def stage_device(work: Path, task_id: str):
    if not os.environ.get("REGION_LOCK_HELD") and not os.environ.get("REGION_LOCK_SLOT"):
        print("refusing: device stage must run under region-lock (use --stage all)", file=sys.stderr)
        return 2
    out = work / "out"
    plan = json.loads((out / "PLAN.json").read_text())
    dev = work / "device"
    dev.mkdir(exist_ok=True)
    t0 = time.time()
    smi_before = rocm_smi("before", work)
    blocks, fails, unknown, executed = [], [], [], True
    for p in plan:
        uid = p["uid"]
        rec = {"uid": uid, "K": p["K"], "artifact_sha256": p["artifact_sha256"]}
        launches = [("dense", work / "blocks" / uid), ("onehot0", work / "onehot" / f"{uid}.0"), ("onehot1", work / "onehot" / f"{uid}.1")]
        for name, d in launches:
            o = dev / f"{uid}.{name}"
            summ, rows = claimed(work, d / "manifest.json", o, task_id)
            res = bool(summ.get("in_window_residency"))
            executed &= res
            gpu_dev = next((r.get("device", "") for r in rows if "device" in r), "")
            rec[f"{name}_rc"] = summ.get("returncode")
            rec[f"{name}_residency"] = res
            rec["device"] = gpu_dev
            gemv_p = o / "operator-output.gemv.f32"
            if not res or not gemv_p.exists() or not gpu_dev.startswith("gfx90a"):
                # gemv-exact failure inside test_runtime is a disagreement (finding); missing residency is UNKNOWN
                stderr = (o / "stderr.txt").read_text() if (o / "stderr.txt").exists() else summ.get("error", "")
                rec[f"{name}_error"] = stderr[-300:]
                (fails if "exact" in stderr or "parity" in stderr else unknown).append(f"{uid}:{name}")
                break
            g = golden_flat(d / "fixture.json")
            gemv = f32(gemv_p)
            if name == "dense":
                mf = f32(o / "operator-output.mfma.f32") if (o / "operator-output.mfma.f32").exists() else []
                rec["dense_gemv_bit_exact"] = bits(gemv) == bits(g)
                rec["dense_rel_l2_gemv"] = rel_l2(gemv, g)
                rec["dense_rel_l2_mfma"] = rel_l2(mf, g) if mf else None
                ok = rec["dense_gemv_bit_exact"] and mf and max(rec["dense_rel_l2_gemv"], rec["dense_rel_l2_mfma"]) <= ENVELOPE
            else:
                ok = bits(gemv) == bits(g) and len(gemv) == 64 * 128
                rec[f"{name}_bit_exact"] = ok
            if summ.get("returncode") != 0 or not ok:
                fails.append(f"{uid}:{name}")
                break
        rec["ok"] = f"{uid}:" not in " ".join(fails + unknown) and all(rec.get(f"{n}_rc") == 0 for n, _ in launches)
        blocks.append(rec)
        log(work, {"unit_id": f"dev:{uid}", **rec})
        if fails or unknown:
            break  # stop-on-answer / stop-on-futility
    smi_after = rocm_smi("after", work)
    n_ok = sum(b["ok"] for b in blocks)
    if unknown or not smi_before["gfx90a"]:
        verdict = "UNKNOWN"
    elif fails:
        verdict = "FAIL"
    elif n_ok == N_BLOCKS and executed:
        verdict = "PASS"
    else:
        verdict = "UNKNOWN"
    receipt = {
        "row": ROW, "id": "DF2-EXL3-CODEC-GATE-DEVICE", "handoff_task": "speculative-decoding.md:DF2-EXL3-CODEC-GATE-DEVICE",
        "at": now(), "verdict": verdict, "gate_class": "futility-only",
        "target": {"model_dir": str(MODEL), "revision": REV, "models_sha256": sha_file(MODEL / "MODELS.sha256")},
        "golden": "portable-direct-v1 (scripts/kernel_rnd/exl3/fixtures.golden); NOT an exllamav3 torch donor",
        "cpu_gate_row": "df2-exl3-codec-gate-real-blocks-r1-20261107",
        "blocks_planned": N_BLOCKS, "blocks_device_ok": n_ok, "fails": fails, "unknown": unknown,
        "envelope_rel_l2": ENVELOPE,
        "max_dense_rel_l2_mfma": max((b.get("dense_rel_l2_mfma") or 0.0) for b in blocks) if blocks else None,
        "max_dense_rel_l2_gemv": max((b.get("dense_rel_l2_gemv") or 0.0) for b in blocks) if blocks else None,
        "onehot_bit_exact_all": all(b.get("onehot0_bit_exact") and b.get("onehot1_bit_exact") for b in blocks) and bool(blocks),
        "hip_device_executed": bool(blocks) and executed,
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "rocm_smi": {"before": smi_before, "after": smi_after},
        "build": {"dir": str(work / "build"), "test_runtime_sha256": sha_file(work / "build/test_runtime")},
        "work_dir": str(work), "elapsed_s": round(time.time() - t0), "blocks": blocks,
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: receipt[k] for k in ("verdict", "blocks_device_ok", "fails", "unknown", "hip_device_executed")}))
    return 0 if verdict in ("PASS", "FAIL") else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["build", "device", "all"], default="all")
    ap.add_argument("--work", type=Path, default=Path("/mnt/raid0/llm/tmp/df2-exl3-gate-device-20261203"))
    ap.add_argument("--task-id", default="DF2-EXL3-CODEC-GATE-DEVICE")
    a = ap.parse_args()
    if a.stage == "build":
        return stage_build(a.work)
    if a.stage == "device":
        return stage_device(a.work, a.task_id)
    rc = stage_build(a.work)
    if rc:
        return rc
    cmd = [str(REGION_LOCK), "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive",
           "--tag", "df2-exl3-codec-gate-device", "--",
           "env", "HIP_VISIBLE_DEVICES=0", "ROCR_VISIBLE_DEVICES=0", "REGION_LOCK_HELD=1",
           sys.executable, str(Path(__file__).resolve()), "--stage", "device", "--work", str(a.work), "--task-id", a.task_id]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
