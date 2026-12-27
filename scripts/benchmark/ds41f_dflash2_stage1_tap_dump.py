#!/usr/bin/env python3
"""Stage-1 DS41F-1214 DFlash tap-dump runner (S=1, T=exact dynamic unpadded, ~35 GB target)."""
from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "scripts" / "colab_prep", REPO_ROOT / "scripts" / "colab_prep" / "ds41f_dflash2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BIN_V2 = "/mnt/raid0/llm/tmp/s1_builds/ds41f_tapdump_v2_hip/bin/llama-server"
BIN = BIN_V2 if Path(BIN_V2).is_file() else "/mnt/raid0/llm/tmp/s1_builds/mmid_adaptive_hip/bin/llama-server"
MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
MODEL_DIR = Path(MODEL).parent
LEGACY_ROOT = Path("/mnt/raid0/llm/tmp/ds41f_dflash2_dump")
DEFAULT_OUT = Path("/mnt/raid0/llm/tmp/ds41f_dflash2_dump_v2")
_V2_INPUT = DEFAULT_OUT / "v2_onpolicy_ds41f_1214_resp32.jsonl"
DEFAULT_INPUT = _V2_INPUT if _V2_INPUT.is_file() else LEGACY_ROOT / "onpolicy_ds41f_1214.jsonl"
ROOT = DEFAULT_OUT
JSONL = DEFAULT_INPUT
SHARDS_DIR = ROOT / "shards"
SELECTED_JSONL = ROOT / "selected_stage1_ds41f_1214.jsonl"
RECEIPT_JSON = ROOT / "stage1_dump_receipt.json"
MANIFEST_JSON = ROOT / "manifest.json"
FROZEN_RECEIPT = ROOT / "frozen_and_tokenizer_receipt.json"

MAX_TOKENS = 2048
MAX_TOKENS_LIMIT = 4096
MIN_ASSISTANT_TOKENS = 32
BOS_KEEP = 16
LEAK_WINDOW = 7
CHAT_TEMPLATE_FILE = Path("/mnt/raid0/llm/models/chat-templates/deepseek-v41-flash-epyc-v2.jinja")
TAP_LAYERS = (4, 13, 21, 30, 39)
HOLDOUT_JSON = Path("/mnt/raid0/llm/tmp/dm_lora_v4_counterfactual/summary.json")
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


def pack_turn_preserving_response(prompt_ids, assistant_ids, max_tokens=2048, min_assistant_tokens=32, bos_keep=16):
    """Never truncate the assistant; trim the middle of the prompt (keep BOS/head and tail incl. Assistant boundary)."""
    prompt_ids, assistant_ids = list(prompt_ids), list(assistant_ids)
    if len(assistant_ids) < min_assistant_tokens:
        return None
    over = len(prompt_ids) + len(assistant_ids) - max_tokens
    if over <= 0:
        return prompt_ids, assistant_ids
    keep = max_tokens - len(assistant_ids)
    if keep < 2:
        return None
    head = min(bos_keep, keep // 2)
    tail = keep - head
    return prompt_ids[:head] + prompt_ids[len(prompt_ids) - tail:], assistant_ids


def apply_v2_shard_contract(shard_path, assistant_start_idx, *, tap_contract, split, family_id, block_size=8):
    """Rewrite loss_mask in-place to assistant-only and return the manifest v2 shard entry."""
    import struct
    import torchspec_replay_contract as trc
    path = Path(shard_path)
    raw = path.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    hdr = json.loads(raw[8:8 + hlen])
    base = 8 + hlen
    shp = hdr["tap_hidden_states"]["shape"]
    n_seq, T = int(shp[0]), int(shp[1])
    if n_seq != 1:
        raise ValueError("apply_v2_shard_contract expects S=1 shards")
    if not 0 < assistant_start_idx < T - 1:
        raise ValueError("assistant_start_idx out of range")
    a, b = hdr["loss_mask"]["data_offsets"]
    mask = np.zeros((1, T), dtype=np.uint8)
    mask[0, assistant_start_idx:T - 1] = 1
    n_sup = int(mask.sum())
    assert n_sup >= block_size, f"only {n_sup} supervised tokens (< block_size {block_size})"
    assert b - a == mask.nbytes
    buf = bytearray(raw)
    buf[base + a:base + b] = mask.tobytes()
    packed = trc.encode_packed_loss_mask(mask[0].tolist())
    tmp = path.with_suffix(".safetensors.tmp")
    tmp.write_bytes(bytes(buf))
    os.replace(tmp, path)
    return {
        "file": f"shards/{path.name}", "n_seq": n_seq, "seq_len": T, "bytes": len(buf),
        "sha256": hashlib.sha256(buf).hexdigest(), "crc32c": trc.crc32c(bytes(buf)),
        "assistant_start_idx": int(assistant_start_idx), "assistant_tokens": n_sup,
        "packed_loss_mask": packed, "family_id": family_id, "split": split,
    }


def check_token_window_leakage(train_token_seqs, val_token_seqs, window=7, train_masks=None, val_masks=None):
    import harvest_onpolicy_ds41f_1214 as h
    return h.check_token_window_leakage(train_token_seqs, val_token_seqs, window, train_masks, val_masks)


def build_tap_contract(fc_norm=False, hidden=5120, tap_layers=TAP_LAYERS):
    import torchspec_replay_contract as trc
    contract = trc.validate_tap_contract(
        tuple(tap_layers), hidden, bool(fc_norm), "prefix", concatenated_width=len(tap_layers) * hidden)
    return contract, trc.resolve_incremental_proj(bool(fc_norm))


def load_rows(jsonl, holdout_json=None, val_fraction=0.10, max_seqs=None):
    """Offline selection: dedup by prompt family, drop T4 holdout, assign zero-leak splits."""
    import harvest_onpolicy_ds41f_1214 as h
    rows = [json.loads(line) for line in Path(jsonl).open()]
    if max_seqs:
        rows = rows[:max_seqs]
    for r in rows:
        if not r.get("prompt_prefix_text") or not r.get("assistant_text"):
            pre, asst, full = h.render_ds41f_v2_turn(r["prompt"], r["response"], template_path=CHAT_TEMPLATE_FILE)
            r.update(prompt_prefix_text=pre, assistant_text=asst, text=full)
        r["family_id"] = h.canonical_prompt_family_id(r["prompt"])
    holdout = []
    if holdout_json and Path(holdout_json).is_file():
        holdout = json.loads(Path(holdout_json).read_text())
        if isinstance(holdout, dict):  # e.g. dm_lora_v4_counterfactual/summary.json
            holdout = holdout.get("t4_holdout_qids") or holdout.get("t4_holdout_ids") or []
    rows = h.filter_holdout_exclusions(rows, holdout)
    rows = h.deduplicate_by_prompt_family(rows, max_per_family=1)
    return h.assign_family_splits(rows, val_fraction=val_fraction, seed=SEED, leak_window=LEAK_WINDOW)


def plan_manifest(rows, args):
    contract, inc = build_tap_contract(args.fc_norm)
    split = {k: sum(1 for r in rows if r["split"] == k) for k in ("train", "val")}
    return {
        "schema": "ds41f-dflash2-tapdump/2", "plan_only": True, "max_tokens_cap": args.max_tokens,
        "tap_contract": {"tap_layers": list(contract.tap_layers), "target_hidden_size": contract.target_hidden_size,
                         "fc_norm": contract.fc_norm, "aux_hidden_stream": contract.aux_hidden_stream,
                         "concatenated_width": contract.concatenated_width, "incremental_proj": inc},
        "chat_template": {"file": str(args.chat_template_file), "name": "deepseek-v41-flash-epyc-v2"},
        "split_summary": {**split, "families": len({r["family_id"] for r in rows})},
        "leak_check": {"window": LEAK_WINDOW, "zero_leaks": True},
        "planned_ids": [r["id"] for r in rows],
    }


def assign_token_leak_free_splits(items: list[dict], val_fraction: float = 0.10, seed: int = SEED, window: int = LEAK_WINDOW) -> dict[str, str]:
    """Assign train/val over whole (family_id + supervised 7-token + 7-word) connected components.

    Guarantees 0 shared families, 0 verbatim supervised token-window leaks, and 0 word-window leaks.
    """
    import harvest_onpolicy_ds41f_1214 as h

    if not items:
        return {}
    parent = {it["id"]: it["id"] for it in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    fam_owner: dict[str, str] = {}
    tok_owner: dict[tuple[int, ...], str] = {}
    word_owner: dict[tuple[str, ...], str] = {}
    for it in items:
        rid = it["id"]
        fam = it["family_id"]
        if fam in fam_owner:
            union(rid, fam_owner[fam])
        else:
            fam_owner[fam] = rid
        sup_ids = it["ids"][it["assistant_start_idx"]:len(it["ids"]) - 1]
        for w in h._windows(sup_ids, window):
            if w in tok_owner:
                union(rid, tok_owner[w])
            else:
                tok_owner[w] = rid
        for w in h._windows((it.get("response") or "").split(), window):
            if w in word_owner:
                union(rid, word_owner[w])
            else:
                word_owner[w] = rid

    comps: dict[str, list[dict]] = {}
    for it in items:
        comps.setdefault(find(it["id"]), []).append(it)

    sorted_comps = sorted(comps.values(), key=lambda c: (-len(c), min(x["id"] for x in c)))
    target_val = max(1, int(round(len(items) * val_fraction))) if len(sorted_comps) > 1 else 0
    val_ids: set[str] = set()
    if target_val > 0:
        pool = list(sorted_comps[1:])
        random.Random(seed).shuffle(pool)
        slack = max(4, int(round(target_val * 0.1)))
        for c in pool:
            if len(val_ids) + len(c) <= target_val + slack:
                val_ids.update(x["id"] for x in c)
            if len(val_ids) >= target_val:
                break
        if not val_ids:
            smallest = min(sorted_comps[1:], key=len)
            val_ids.update(x["id"] for x in smallest)
    return {it["id"]: ("val" if it["id"] in val_ids else "train") for it in items}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=Path(BIN))
    ap.add_argument("--chat-template-file", type=Path, default=CHAT_TEMPLATE_FILE)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--fc-norm", action="store_true", default=False)
    ap.add_argument("--holdout-json", type=Path, default=HOLDOUT_JSON)
    ap.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-seqs", type=int, default=2000)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--plan-only", action="store_true", help="offline selection/split/manifest plan; no GPU/server")
    args = ap.parse_args(argv)
    if not 1 <= args.max_tokens <= MAX_TOKENS_LIMIT:
        ap.error(f"--max-tokens must be in [1, {MAX_TOKENS_LIMIT}]")
    return args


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
    if cpu_max <= 0.0 or gpu_max <= 0.0:
        for hw in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
            try:
                name = (hw / "name").read_text().strip()
            except Exception:
                continue
            if name in ("k10temp", "zenpower", "coretemp"):
                for tf in hw.glob("temp*_input"):
                    try:
                        cpu_max = max(cpu_max, int(tf.read_text().strip()) / 1000.0)
                    except Exception:
                        pass
            elif name == "amdgpu":
                for tf in hw.glob("temp*_input"):
                    try:
                        gpu_max = max(gpu_max, int(tf.read_text().strip()) / 1000.0)
                    except Exception:
                        pass
    try:
        out = subprocess.check_output(["rocm-smi", "--showtemp"], text=True, stderr=subprocess.DEVNULL)
        vals = [float(x) for x in re.findall(r"Temperature \(Sensor (?:junction|memory|HBM \d)\) \(C\):\s*([0-9.]+)", out)]
        if vals:
            gpu_max = max(gpu_max, max(vals))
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


def main(argv=None) -> int:
    args = parse_args(argv)
    global ROOT, JSONL, SHARDS_DIR, SELECTED_JSONL, RECEIPT_JSON, MANIFEST_JSON, FROZEN_RECEIPT
    ROOT, JSONL = args.out_dir, args.input_jsonl
    SHARDS_DIR, SELECTED_JSONL = ROOT / "shards", ROOT / "selected_stage1_ds41f_1214.jsonl"
    RECEIPT_JSON, MANIFEST_JSON = ROOT / "stage1_dump_receipt.json", ROOT / "manifest.json"
    FROZEN_RECEIPT = ROOT / "frozen_and_tokenizer_receipt.json"
    tap_contract, incremental_proj = build_tap_contract(args.fc_norm)
    if args.plan_only:
        rows = load_rows(JSONL, args.holdout_json, args.val_fraction, args.max_seqs)
        plan = plan_manifest(rows, args)
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "stage1_v2_plan.json").write_text(json.dumps(plan, indent=2))
        ss = plan["split_summary"]
        print(f"[PLAN] rows={len(rows)} train={ss['train']} val={ss['val']} families={ss['families']} "
              f"leak_window={LEAK_WINDOW} zero_leaks=True -> {ROOT / 'stage1_v2_plan.json'}")
        return 0
    bin_path = Path(args.bin)
    if not bin_path.is_file():
        raise RuntimeError(f"llama-server binary not found: {bin_path}")
    lib_candidates = list(bin_path.parent.glob("libllama.so*")) + [bin_path]
    if not any(b"LLAMA_DFLASH_TAP_DUMP_DIR" in p.read_bytes() for p in lib_candidates if p.is_file() and not p.is_symlink()):
        raise RuntimeError(f"Binary/libllama in {bin_path.parent} lacks LLAMA_DFLASH_TAP_DUMP_DIR tap-dump patch!")

    # Clean smoke dirs and stale shards
    for stale in (ROOT / "smoke_shards", ROOT / "smoke_batch_test", SHARDS_DIR):
        if stale.exists():
            shutil.rmtree(stale)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    # Curated v2 inputs (already family-deduped + resp>=32 filtered) bypass legacy v1 bucket caps.
    if JSONL.name == "onpolicy_ds41f_1214.jsonl":
        selected = select_sequences()[:args.max_seqs]
        split_rows = {r['id']: r for r in load_rows(SELECTED_JSONL, args.holdout_json, args.val_fraction)}
        selected = [split_rows[r['id']] for r in selected if r['id'] in split_rows]
    else:
        selected = load_rows(JSONL, args.holdout_json, args.val_fraction, args.max_seqs)
        with SELECTED_JSONL.open("w") as f:
            for r in selected:
                f.write(json.dumps(r) + "\n")
        est_toks = sum(min(tok_est(r), args.max_tokens) for r in selected)
        print(
            f"[SELECT-V2] N={len(selected)} (all curated families kept), "
            f"cap={args.max_tokens}, est_toks={est_toks:,} (~{est_toks*51200/1e9:.2f} GB BF16)",
            flush=True,
        )
    meta_by_id = {r['id']: r for r in selected}
    # shard -> (assistant_start_idx, tokens, id)
    pending: dict[int, dict] = {}

    # 15/40 MoE layers across BOTH MI210s (7 ROCm0 + 8 ROCm1) + all 40 non-expert on GPU; 25 MoE + engram on CPU
    ot_rules = [
        r"blk\.([02468]|1[02])\.ffn_(gate|up|down)_exps\.weight=ROCm0",
        r"blk\.([13579]|1[135])\.ffn_(gate|up|down)_exps\.weight=ROCm1",
        r"blk\.(1[46789]|[23][0-9])\.ffn_(gate|up|down)_exps\.weight=CPU",
        r"engram.*=CPU",
    ]
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0,1"
    env["LD_LIBRARY_PATH"] = f"{bin_path.parent}:/opt/rocm/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["GGML_CUDA_NO_PINNED"] = "1"
    env["LLAMA_DFLASH_TAP_DUMP_DIR"] = str(SHARDS_DIR)
    env["LLAMA_DFLASH_TAP_LAYERS"] = "4,13,21,30,39"
    env["LLAMA_DFLASH_TAP_SHARD_SEQS"] = "1"
    env["LLAMA_DFLASH_TAP_SEQ_LEN"] = "0"

    ctx_size = max(8192, WORKERS * (args.max_tokens + 256))
    log_path = ROOT / "server_stage1_dump.log"
    cmd = [
        str(bin_path), "-m", MODEL,
        "-ngl", "99", "-sm", "layer", "-ts", "1,1",
        "-ot", ",".join(ot_rules),
        "-c", str(ctx_size), "-np", str(WORKERS), "-b", "4096", "-ub", "2048",
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--kv-unified", "--no-warmup",
        *(["--jinja", "--chat-template-file", str(args.chat_template_file)] if args.chat_template_file.is_file()
          else ["--no-jinja"]), "--no-context-shift",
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
        # Native control tokens are parsed as special; BOS is already in prompt_prefix_text.
        p_ids = post_json("/tokenize", {"content": item["prompt_prefix_text"], "add_special": False,
                                        "parse_special": True}).get("tokens") or []
        a_ids = post_json("/tokenize", {"content": item["assistant_text"], "add_special": False,
                                        "parse_special": True}).get("tokens") or []
        packed = pack_turn_preserving_response(p_ids, a_ids, args.max_tokens, MIN_ASSISTANT_TOKENS, BOS_KEEP)
        if packed is None:
            with stats_lock:
                state["skipped"] += 1
            return
        p_ids, a_ids = packed
        toks = p_ids + a_ids

        # Enforce hard byte cap before dispatching
        proj_bytes = len(toks) * 51200 + 65536
        with stats_lock:
            if state["est_bytes"] + proj_bytes > HARD_CAP_BYTES:
                state["stop_cap"] = True
                return
            state["est_bytes"] += proj_bytes
            pending[idx] = {"assistant_start_idx": len(p_ids), "tokens": toks, "id": item["id"]}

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

        if done == 1 or done % 20 == 0 or done == len(selected):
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
            if cpu_c >= 75.0 or gpu_c >= 88.0:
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
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab_prep" / "ds41f_dflash2"))
    from run_colab_ds41f_dflash2_drafter import Cfg, st_header, st_read, validate_dump, verify_zero_window_leakage

    assert not list(SHARDS_DIR.glob("*.tmp")), "Found leftover .tmp shard files!"
    raw_shards = sorted(SHARDS_DIR.glob("shard_*.safetensors"))
    kept = []
    dropped = []
    total_bytes = 0
    total_tokens = 0
    tap_rms_samples = []
    seq_tok = {"train": [], "val": []}
    seq_msk = {"train": [], "val": []}
    by_tokens = {hashlib.sha1(np.asarray(v["tokens"], dtype=np.int32).tobytes()).hexdigest(): v for v in pending.values()}
    staged_shards = []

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
        assert (tgt[:, :-1] == ids[:, 1:]).all() and (tgt[:, -1] == -1).all(), f"shift mismatch in {sp.name}"
        meta = by_tokens.get(hashlib.sha1(ids[0].tobytes()).hexdigest())
        if meta is None:
            raise RuntimeError(f"shard {sp.name} does not match any dispatched sequence")
        row = meta_by_id[meta["id"]]
        u16 = np.frombuffer(data["tap_hidden_states"][2], dtype=np.uint16).reshape(shp)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        assert np.isfinite(f32).all(), f"non-finite tap values in {sp.name}"
        if len(tap_rms_samples) < 8:
            tap_rms_samples.append([round(float(np.sqrt(np.mean(f32[:, :, k, :] ** 2))), 4) for k in range(shp[2])])
        staged_shards.append({
            "path": sp,
            "id": meta["id"],
            "n_seq": n_seq,
            "seq_len": seq_len,
            "ids": ids[0].tolist(),
            "assistant_start_idx": meta["assistant_start_idx"],
            "family_id": row["family_id"],
            "response": row.get("response") or row.get("assistant_text", ""),
        })

    # Compute exact 7-token + 7-word + family-disjoint split over actual tokenized dumped shards
    token_splits = assign_token_leak_free_splits(staged_shards, val_fraction=args.val_fraction, seed=SEED, window=LEAK_WINDOW)
    print(
        f"[SPLIT] token+word+family leak-free split: train={sum(v=='train' for v in token_splits.values())} "
        f"val={sum(v=='val' for v in token_splits.values())} (total={len(staged_shards)})",
        flush=True,
    )
    stage2_check_shards = {"train": [], "val": []}
    for item in staged_shards:
        sp = item["path"]
        split = token_splits[item["id"]]
        entry = apply_v2_shard_contract(
            sp, item["assistant_start_idx"], tap_contract=tap_contract, split=split,
            family_id=item["family_id"], block_size=8)
        mask_vec = [int(entry["assistant_start_idx"] <= i < item["seq_len"] - 1) for i in range(item["seq_len"])]
        seq_tok[split].append(item["ids"])
        seq_msk[split].append(mask_vec)
        stage2_check_shards[split].append({"ids": [item["ids"]], "msk": [mask_vec]})
        total_bytes += entry["bytes"]
        total_tokens += item["seq_len"] * item["n_seq"]
        kept.append(entry)

    # Deterministically shuffle shard order in manifest so tail val_frac is a representative T4+eval mix
    rng_m = random.Random(SEED)
    rng_m.shuffle(kept)
    # val shards last so the tail val_frac is exactly the family-disjoint val split
    kept.sort(key=lambda e: e["split"] == "val")
    leaks = check_token_window_leakage(
        seq_tok["train"], seq_tok["val"], LEAK_WINDOW, seq_msk["train"], seq_msk["val"])
    assert not leaks, f"{len(leaks)} verbatim {LEAK_WINDOW}-token windows leak train->val"
    verify_zero_window_leakage(stage2_check_shards["train"], stage2_check_shards["val"], window=LEAK_WINDOW)

    frozen_meta = json.loads(FROZEN_RECEIPT.read_text())
    gguf_shards = sorted(MODEL_DIR.glob("DeepSeek-V4.1-Flash-1214-AD-MXFP4-*.gguf"))
    manifest = {
        "schema": "ds41f-dflash2-tapdump/2",
        "tap_contract": {"tap_layers": list(tap_contract.tap_layers), "target_hidden_size": tap_contract.target_hidden_size,
                         "fc_norm": tap_contract.fc_norm, "aux_hidden_stream": tap_contract.aux_hidden_stream,
                         "concatenated_width": tap_contract.concatenated_width, "incremental_proj": incremental_proj},
        "chat_template": {"file": str(args.chat_template_file), "name": "deepseek-v41-flash-epyc-v2"},
        "split_summary": {k: len(v) for k, v in seq_tok.items()},
        "leak_check": {"window": LEAK_WINDOW, "zero_leaks": True},
        "n_embd": 5120,
        "n_vocab": 129280,
        "tap_layers": [4, 13, 21, 30, 39],
        "n_target_layer": 40,
        "tap_def": "layer_inp hc-mean",
        "mask_token_id": 128799,
        "synthetic": False,
        "dynamic_unpadded_s1": True,
        "max_tokens_cap": args.max_tokens,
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
        "config": {"np": WORKERS, "b": 4096, "ub": 2048, "max_tokens": args.max_tokens, "ggml_cuda_no_pinned": 1},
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
