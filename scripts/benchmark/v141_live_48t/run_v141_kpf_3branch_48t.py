#!/usr/bin/env python3
"""Cool-48T live combined verification for V141-KPF-3BRANCH (8de79f63a, Nodes 2+3 48-95, HIP_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BIN_DIR = Path("/mnt/raid0/llm/tmp/build-v141-kpf-3branch/bin")
LLAMA_SERVER = BIN_DIR / "llama-server"
TINY_MODEL = Path("/mnt/raid0/llm/tmp/s1-qwen4-oracle/qwen4_oracle_work/qwen4_tiny_f16.gguf")
LIVE_MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
SLOT_DIR = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/kpf_slots_live")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-KPF-3BRANCH-48T-RECEIPT.json")
PORT = 18417


def read_k10temp_c() -> float | None:
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = h / "name"
        if name_p.is_file() and name_p.read_text().strip() == "k10temp":
            t_p = h / "temp1_input"
            if t_p.is_file():
                return round(int(t_p.read_text().strip()) / 1000.0, 2)
    return None


def run_pinned(cmd: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    full = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        *cmd,
    ]
    return subprocess.run(full, env=env, capture_output=True, text=True, check=True)


def http_json(path: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(proc: subprocess.Popen, timeout: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            if http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server health timeout")


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()

    # 1. Individual C++ regression suites on Cool-48T
    r_thin = run_pinned([str(BIN_DIR / "test-kpf-ckpt-thinning-25592")])
    r_disk = run_pinned([str(BIN_DIR / "test-kpf-staged-disk")])
    r_snap = run_pinned([str(BIN_DIR / "test-snapslot-ckpt"), "-m", str(TINY_MODEL)])

    # 2. Combined live Cool-48T server test (thinning + rollback + inline & staged disk save/restore)
    if SLOT_DIR.exists():
        shutil.rmtree(SLOT_DIR)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        str(LLAMA_SERVER),
        "-m", str(LIVE_MODEL),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-t", "48", "-tb", "48",
        "-np", "1", "-c", "8192",
        "-b", "512", "-ub", "512",
        "--ctx-checkpoints", "4",
        "--slot-save-path", str(SLOT_DIR),
        "--reasoning", "off",
    ]
    log_f = (OUT_JSON.parent / "kpf_3branch_server.log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_health(proc)
        base = (
            "System architecture specification for hybrid Gated Delta Net and full attention "
            "checkpoint thinning, indexer rollback, and atomic staged disk slot restoration. "
        )
        # Growing multi-turn sequence exercising checkpoint thinning (>4 turns with --ctx-checkpoints 4)
        turn_cache_ns = []
        prompt = base * 8
        for step in range(5):
            prompt = prompt + f" Turn {step}: confirm state integrity step {step}."
            r = http_json("/completion", {
                "prompt": prompt, "n_predict": 8, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True
            })
            turn_cache_ns.append(int(r.get("timings", {}).get("cache_n", 0)))

        # Baseline continuation on the grown prompt
        probe_prompt = prompt + " Final verification answer:"
        ref_res = http_json("/completion", {
            "prompt": probe_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True
        })
        ref_text = ref_res.get("content", "")

        # Save inline, erase, restore inline, verify exact continuation
        save_inline = http_json("/slots/0?action=save", {"filename": "inline_slot.bin"})
        _ = http_json("/slots/0?action=erase", {})
        rest_inline = http_json("/slots/0?action=restore", {"filename": "inline_slot.bin"})
        inline_res = http_json("/completion", {
            "prompt": probe_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True
        })
        inline_match = (inline_res.get("content", "") == ref_text) and len(ref_text) > 0

        # Save staged=true, erase, restore staged=true, verify exact continuation & 0 temp leaks
        save_staged = http_json("/slots/0?action=save", {"filename": "staged_slot.bin", "staged": True})
        _ = http_json("/slots/0?action=erase", {})
        rest_staged = http_json("/slots/0?action=restore", {"filename": "staged_slot.bin", "staged": True})
        staged_res = http_json("/completion", {
            "prompt": probe_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True
        })
        staged_match = (staged_res.get("content", "") == ref_text) and len(ref_text) > 0

        # Also test prompt rollback to earlier prefix (turn 2) after restore
        rollback_prompt = (base * 8) + " Turn 0: confirm state integrity step 0. Rollback branch:"
        rb_res = http_json("/completion", {
            "prompt": rollback_prompt, "n_predict": 16, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True
        })
        rb_cache_n = int(rb_res.get("timings", {}).get("cache_n", 0))
        rb_ok = len(rb_res.get("content", "")) > 0

        slot_files = sorted(p.name for p in SLOT_DIR.iterdir())
        temp_leaks = [f for f in slot_files if ".tmp" in f or ".part" in f]
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)
    all_pass = inline_match and staged_match and rb_ok and (len(temp_leaks) == 0)

    out = {
        "box": "V141-KPF-3BRANCH",
        "branch": "fork/experimental/v14.1-kpf-3branch-20261227@8de79f63a",
        "base": "v14@3be46ad2a",
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 -t 48, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "cpp_regressions": {
            "test_kpf_ckpt_thinning_25592": r_thin.stdout.strip().splitlines()[-1] if r_thin.stdout.strip() else "PASS",
            "test_kpf_staged_disk": r_disk.stdout.strip().splitlines()[-1] if r_disk.stdout.strip() else "PASS",
            "test_snapslot_ckpt": r_snap.stdout.strip().splitlines()[-1] if r_snap.stdout.strip() else "PASS",
        },
        "live_server_combined": {
            "model": LIVE_MODEL.name,
            "turn_cache_ns": turn_cache_ns,
            "inline_save": save_inline,
            "inline_restore": rest_inline,
            "inline_greedy_exact_match": inline_match,
            "inline_restored_cache_n": int(inline_res.get("timings", {}).get("cache_n", 0)),
            "staged_save": save_staged,
            "staged_restore": rest_staged,
            "staged_greedy_exact_match": staged_match,
            "staged_restored_cache_n": int(staged_res.get("timings", {}).get("cache_n", 0)),
            "rollback_cache_n": rb_cache_n,
            "rollback_ok": rb_ok,
            "slot_files": slot_files,
            "temp_leaks": temp_leaks,
        },
        "verdict": "GO" if all_pass else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        "inline_match": inline_match,
        "staged_match": staged_match,
        "rollback_cache_n": rb_cache_n,
        "temp_leaks": len(temp_leaks),
    }, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
