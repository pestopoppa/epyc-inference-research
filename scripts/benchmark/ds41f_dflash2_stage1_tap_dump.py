#!/usr/bin/env python3
"""Stage-1 DS41F-1214 DFlash tap-dump runner (S=1, T=exact dynamic unpadded, ~35 GB target)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

BIN = "/mnt/raid0/llm/tmp/s1_builds/mmid_adaptive_hip/bin/llama-server"
MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
MODEL_DIR = Path(MODEL).parent
ROOT = Path("/mnt/raid0/llm/tmp/ds41f_dflash2_dump")
JSONL = ROOT / "onpolicy_ds41f_1214.jsonl"
SHARDS_DIR = ROOT / "shards"
SELECTED_JSONL = ROOT / "selected_stage1_ds41f_1214.jsonl"
RECEIPT_JSON = ROOT / "stage1_dump_receipt.json"
MANIFEST_JSON = ROOT / "manifest.json"
FROZEN_RECEIPT = ROOT / "frozen_and_tokenizer_receipt.json"

MAX_TOKENS = 1152
MIN_TOKENS = 48
HARD_CAP_BYTES = 41 * 1024**3  # 41 GiB (< 42 GB hard cap)
PORT = 18332
WORKERS = 4
SEED = 42


def tok_est(r: dict) -> int:
    return int(r.get("exact_tokens") or r.get("est_tokens") or max(1, len(r.get("text", "")) // 4))


def resp_len(r: dict) -> int:
    return len(r.get("response") or "")


def select_sequences() -> list[dict]:
    rows = [json.loads(line) for line in JSONL.open()]
    t4 = [r for r in rows if r.get("source_kind") == "t4" and tok_est(r) >= MIN_TOKENS]
    ev = [r for r in rows if r.get("source_kind") == "eval" and tok_est(r) >= 64]

    b_short = [r for r in ev if tok_est(r) < 384]
    b_mid = [r for r in ev if 384 <= tok_est(r) < 1024]
    b_long = [r for r in ev if tok_est(r) >= 1024]

    rng = random.Random(SEED)

    def pick(bucket: list[dict], k: int) -> list[dict]:
        ordered = sorted(bucket, key=lambda r: (resp_len(r), tok_est(r)), reverse=True)
        pool = ordered[: max(k, int(len(ordered) * 0.85))]
        rng.shuffle(pool)
        return pool[:k]

    selected = list(t4) + pick(b_short, 144) + pick(b_mid, 325) + pick(b_long, 325)
    rng.shuffle(selected)

    with SELECTED_JSONL.open("w") as f:
        for r in selected:
            f.write(json.dumps(r) + "\n")

    est_toks = sum(min(tok_est(r), MAX_TOKENS) for r in selected)
    print(
        f"[SELECT] N={len(selected)} (t4={len(t4)}, eval={len(selected)-len(t4)}), "
        f"cap={MAX_TOKENS}, est_toks={est_toks:,} (~{est_toks*51200/1e9:.2f} GB BF16)",
        flush=True,
    )
    return selected


def cpu_gpu_temps() -> tuple[float, float]:
    cpu_max = 0.0
    gpu_max = 0.0
    try:
        out = subprocess.check_output(["sensors"], text=True, stderr=subprocess.DEVNULL)
        vals = [float(x) for x in re.findall(r"(?:Tctl|Tccd\d+):\s*\+([0-9.]+)°C", out)]
        if vals:
            cpu_max = max(vals)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["rocm-smi", "--showtemp"], text=True, stderr=subprocess.DEVNULL)
        vals = [float(x) for x in re.findall(r"Temperature \(Sensor (?:junction|memory|HBM \d)\) \(C\):\s*([0-9.]+)", out)]
        if vals:
            gpu_max = max(vals)
    except Exception:
        pass
    return cpu_max, gpu_max


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


def main() -> int:
    # Clean smoke dirs and stale shards
    for stale in (ROOT / "smoke_shards", ROOT / "smoke_batch_test", SHARDS_DIR):
        if stale.exists():
            shutil.rmtree(stale)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    selected = select_sequences()

    # 15/40 MoE layers across BOTH MI210s (7 ROCm0 + 8 ROCm1) + all 40 non-expert on GPU; 25 MoE + engram on CPU
    ot_rules = [
        r"blk\.([02468]|1[02])\.ffn_(gate|up|down)_exps\.weight=ROCm0",
        r"blk\.([13579]|1[135])\.ffn_(gate|up|down)_exps\.weight=ROCm1",
        r"blk\.(1[46789]|[23][0-9])\.ffn_(gate|up|down)_exps\.weight=CPU",
        r"engram.*=CPU",
    ]
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0,1"
    env["LD_LIBRARY_PATH"] = "/mnt/raid0/llm/tmp/s1_builds/mmid_adaptive_hip/bin:/opt/rocm/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["GGML_CUDA_NO_PINNED"] = "1"
    env["LLAMA_DFLASH_TAP_DUMP_DIR"] = str(SHARDS_DIR)
    env["LLAMA_DFLASH_TAP_LAYERS"] = "4,13,21,30,39"
    env["LLAMA_DFLASH_TAP_SHARD_SEQS"] = "1"
    env["LLAMA_DFLASH_TAP_SEQ_LEN"] = "0"

    log_path = ROOT / "server_stage1_dump.log"
    cmd = [
        BIN, "-m", MODEL,
        "-ngl", "99", "-sm", "layer", "-ts", "1,1",
        "-ot", ",".join(ot_rules),
        "-c", "8192", "-np", str(WORKERS), "-b", "4096", "-ub", "2048",
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--kv-unified", "--no-warmup",
        "--no-jinja", "--chat-template", "chatml", "--no-context-shift",
        "-t", "48", "-tb", "48", "--host", "127.0.0.1", "--port", str(PORT),
    ]
    t_load0 = time.monotonic()
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

    stats_lock = threading.Lock()
    state = {
        "done": 0,
        "skipped": 0,
        "tokens": 0,
        "est_bytes": 0,
        "stop_cap": False,
        "max_cpu_c": 0.0,
        "max_gpu_c": 0.0,
        "thermal_pauses": 0,
    }
    t_start = 0.0
    vrams = []

    def process_item(idx_item: tuple[int, dict]) -> None:
        idx, item = idx_item
        with stats_lock:
            if state["stop_cap"]:
                return
        # Tokenize and cap cleanly at MAX_TOKENS without splitting UTF-8
        tok_resp = post_json("/tokenize", {"content": item["text"], "add_special": True})
        toks = tok_resp.get("tokens") or []
        if len(toks) < 32:
            with stats_lock:
                state["skipped"] += 1
            return
        if len(toks) > MAX_TOKENS:
            toks = toks[:MAX_TOKENS]

        # Enforce hard byte cap before dispatching
        proj_bytes = len(toks) * 51200 + 65536
        with stats_lock:
            if state["est_bytes"] + proj_bytes > HARD_CAP_BYTES:
                state["stop_cap"] = True
                return
            state["est_bytes"] += proj_bytes

        r = post_json(
            "/completion",
            {"prompt": toks, "n_predict": 1, "temperature": 0.0, "cache_prompt": False},
        )
        pn = int(r.get("timings", {}).get("prompt_n", len(toks)))

        with stats_lock:
            state["done"] += 1
            state["tokens"] += pn
            done = state["done"]
            tot_tok = state["tokens"]
            est_gb = state["est_bytes"] / 1e9

        if done % 40 == 0 or done == len(selected):
            cpu_c, gpu_c = cpu_gpu_temps()
            with stats_lock:
                state["max_cpu_c"] = max(state["max_cpu_c"], cpu_c)
                state["max_gpu_c"] = max(state["max_gpu_c"], gpu_c)
            elapsed = time.monotonic() - t_start
            eff_tps = tot_tok / max(elapsed, 1e-6)
            rem = max(0, len(selected) - done)
            eta_m = (rem * (tot_tok / max(done, 1))) / max(eff_tps, 1.0) / 60.0
            print(
                f"[PROG] {done:4d}/{len(selected)} | toks={tot_tok:,} ({est_gb:.2f} GB) | "
                f"eff={eff_tps:.1f} t/s | cpu={cpu_c:.1f}C gpu={gpu_c:.1f}C | eta={eta_m:.1f}m",
                flush=True,
            )
            if cpu_c >= 78.0 or gpu_c >= 88.0:
                with stats_lock:
                    state["thermal_pauses"] += 1
                print(f"[THERMAL] Guard triggered (cpu={cpu_c}C gpu={gpu_c}C), sleeping 15s...", flush=True)
                time.sleep(15.0)

    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early rc={proc.returncode}:\n" + log_path.read_text(errors="replace")[-2000:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Server health timeout")

        load_s = time.monotonic() - t_load0
        vrams = [
            (p.name, round(int(p.read_text().strip()) / 1024**3, 2))
            for p in sorted(Path(f"/sys/class/kfd/kfd/proc/{proc.pid}").glob("vram_*"))
            if int(p.read_text().strip()) > 0
        ]
        print(f"[READY] Server loaded in {load_s:.1f}s | KFD VRAM (GiB): {vrams}", flush=True)

        t_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(process_item, enumerate(selected)))
        dump_wall = time.monotonic() - t_start
        print(
            f"[DUMP_DONE] done={state['done']} skipped={state['skipped']} stop_cap={state['stop_cap']} "
            f"tokens={state['tokens']:,} wall={dump_wall:.1f}s ({state['tokens']/max(dump_wall,1e-6):.2f} eff tok/s)",
            flush=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # Validate every dumped shard, drop startup dummy shards (T < 32), and build manifest.json
    sys.path.insert(0, "/mnt/raid0/llm/tmp/s4_wave5_ds41f_dflash2_stage")
    from run_colab_ds41f_dflash2_drafter import Cfg, st_header, st_read, validate_dump

    assert not list(SHARDS_DIR.glob("*.tmp")), "Found leftover .tmp shard files!"
    raw_shards = sorted(SHARDS_DIR.glob("shard_*.safetensors"))
    kept = []
    dropped = []
    total_bytes = 0
    total_tokens = 0
    tap_rms_samples = []

    for sp in raw_shards:
        hdr, _ = st_header(sp)
        shp = hdr["tap_hidden_states"]["shape"]
        n_seq, seq_len = shp[0], shp[1]
        if seq_len < 32:
            dropped.append((sp.name, seq_len))
            sp.unlink()
            continue
        # Verify structural & numerical invariants on every shard
        data = st_read(sp)
        ids = np.frombuffer(data["input_ids"][2], dtype=np.int32).reshape(n_seq, seq_len)
        tgt = np.frombuffer(data["target_ids"][2], dtype=np.int32).reshape(n_seq, seq_len)
        msk = np.frombuffer(data["loss_mask"][2], dtype=np.uint8).reshape(n_seq, seq_len)
        assert (tgt[:, :-1] == ids[:, 1:]).all() and (tgt[:, -1] == -1).all(), f"shift mismatch in {sp.name}"
        assert (msk[:, :-1] == 1).all() and (msk[:, -1] == 0).all(), f"mask mismatch in {sp.name}"
        u16 = np.frombuffer(data["tap_hidden_states"][2], dtype=np.uint16).reshape(shp)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        assert np.isfinite(f32).all(), f"non-finite tap values in {sp.name}"
        if len(tap_rms_samples) < 8:
            tap_rms_samples.append([round(float(np.sqrt(np.mean(f32[:, :, k, :] ** 2))), 4) for k in range(shp[2])])
        sz = sp.stat().st_size
        total_bytes += sz
        total_tokens += seq_len * n_seq
        kept.append({
            "file": f"shards/{sp.name}",
            "n_seq": n_seq,
            "seq_len": seq_len,
            "bytes": sz,
            "sha256": sha256_file(sp),
        })

    # Deterministically shuffle shard order in manifest so tail val_frac is a representative T4+eval mix
    rng_m = random.Random(SEED)
    rng_m.shuffle(kept)

    frozen_meta = json.loads(FROZEN_RECEIPT.read_text())
    gguf_shards = sorted(MODEL_DIR.glob("DeepSeek-V4.1-Flash-1214-AD-MXFP4-*.gguf"))
    manifest = {
        "schema": "ds41f-dflash2-tapdump/1",
        "n_embd": 5120,
        "n_vocab": 129280,
        "tap_layers": [4, 13, 21, 30, 39],
        "n_target_layer": 40,
        "tap_def": "layer_inp hc-mean",
        "mask_token_id": 128799,
        "synthetic": False,
        "dynamic_unpadded_s1": True,
        "max_tokens_cap": MAX_TOKENS,
        "total_sequences": len(kept),
        "total_tokens": total_tokens,
        "total_shard_bytes": total_bytes,
        "frozen_sha256": frozen_meta["frozen_sha256"],
        "tokenizer_sha256": frozen_meta["tokenizer_sha256"],
        "target_gguf": {
            "path": MODEL,
            "n_shards": len(gguf_shards),
            "shard_files": [p.name for p in gguf_shards],
            "token_embd_raw_sha256": frozen_meta["token_embd_source"]["raw_sha256"],
            "output_raw_sha256": frozen_meta["output_source"]["raw_sha256"],
        },
        "shards": kept,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n")

    errs = validate_dump(ROOT, Cfg(), check_sha=True)
    print(f"[VALIDATE] validate_dump errors={errs} (kept={len(kept)}, dropped_startup={dropped})", flush=True)
    assert errs == [], f"validate_dump failed: {errs}"

    receipt = {
        "schema": "epyc.colab.ds41f_dflash2_stage1_dump.v1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary": "v14@3be46ad2a + v14_ds41f_dflash_tap_dump.patch",
        "hardware": "2x MI210 (15/40 MoE + 40/40 non-expert) + 48T EPYC 9655 Nodes 2+3 (48-95 --interleave=2,3)",
        "kfd_vram_gib": vrams,
        "config": {"np": WORKERS, "b": 4096, "ub": 2048, "max_tokens": MAX_TOKENS, "ggml_cuda_no_pinned": 1},
        "sequences_dumped": len(kept),
        "sequences_skipped": state["skipped"],
        "startup_dummy_dropped": dropped,
        "total_tokens": total_tokens,
        "total_shard_gb": round(total_bytes / 1e9, 3),
        "total_shard_gib": round(total_bytes / 1024**3, 3),
        "dump_wall_s": round(dump_wall, 2),
        "effective_prefill_tps": round(total_tokens / max(dump_wall, 1e-6), 2),
        "max_cpu_c": state["max_cpu_c"],
        "max_gpu_c": state["max_gpu_c"],
        "thermal_pauses": state["thermal_pauses"],
        "sample_tap_rms": tap_rms_samples,
        "validate_dump_errors": errs,
        "manifest_path": str(MANIFEST_JSON),
    }
    RECEIPT_JSON.write_text(json.dumps(receipt, indent=2) + "\n")
    print("[COMPLETE]", json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
