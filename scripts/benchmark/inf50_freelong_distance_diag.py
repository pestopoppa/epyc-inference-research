#!/usr/bin/env python3
"""INF50-FREELONG-DISTANCE-DIAG-1 -- DFlash2 acceptance vs needle distance at fixed ~32K context.

FreeLong (intake-3358) claims long-input acceptance loss is driven by *distance* of the needed
text from the decode point, not by length. Holding prompt length fixed (~31.5-32K tokens) and
moving a structured needle to d4k/d8k/d16k/d32k isolates that. 3 needles x 4 depths = 12 runs,
temp 0, n_predict 192, cache_prompt=false + unique per-run prefix (no KV reuse).

Gate: NO-GO for a FreeLong port if d4k->d32k mean-accepted-per-step drop <= 15%; GO if > 15%.
"""
from __future__ import annotations

import atexit
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RL = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
BIN = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin/llama-server"
TARGET = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
OUT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261130/INF50-FREELONG-DISTANCE-DIAG-1.json"
LOG = Path("/tmp/inf50_freelong_server.log")
CTX, N_PRED, TARGET_PROMPT = 36864, 192, 31750
N_MAX = 8  # promoted DFlash2 recipe (clamped server-side to block_size-1)
DEPTHS = {"d4k": 4000, "d8k": 8000, "d16k": 16000, "d32k": 30000}
GATE = 0.15

NEEDLES = [
    dict(name="KESTREL-9", keys=["KESTREL-9", "4096", "Zstd level 7", "11.5", "ring buffer"],
         text="SPEC BLOCK KESTREL-9: The KESTREL-9 telemetry relay batches 4096 samples per frame. "
              "Each frame is compressed with Zstd level 7 before transmission over the uplink. "
              "Frames that miss their 11.5 millisecond deadline are dropped rather than retried. "
              "Incoming frames are staged in a lock-free ring buffer of 64 slots pinned to core 3. "
              "Operators must rotate the relay signing key every 19 days."),
    dict(name="HALCYON-ORE", keys=["HALCYON-ORE", "cobalt", "742", "nitrogen", "triple-redundant"],
         text="SPEC BLOCK HALCYON-ORE: The HALCYON-ORE smelter line refines cobalt concentrate at 742 degrees Celsius. "
              "The furnace atmosphere is purged with nitrogen at 3.2 bar to prevent oxidation. "
              "Temperature is monitored by triple-redundant thermocouples voting two-of-three. "
              "If two sensors disagree by more than 9 degrees, the line enters a controlled cooldown. "
              "Slag is tapped every 47 minutes into water-cooled ladles."),
    dict(name="ORCHID-LATTICE", keys=["ORCHID-LATTICE", "Raft", "five", "250", "Merkle"],
         text="SPEC BLOCK ORCHID-LATTICE: The ORCHID-LATTICE ledger replicates state using the Raft consensus protocol. "
              "A cluster always runs five voting replicas across three availability zones. "
              "Leader heartbeats are sent every 250 milliseconds, and elections time out after 1.4 seconds. "
              "Snapshots are verified with a Merkle tree whose leaves cover 8 megabyte chunks. "
              "Clients must retry writes with exponential backoff capped at 30 seconds."),
]
QUESTION = ("Using only the document above, find the SPEC BLOCK named {name}. Write a detailed technical "
            "summary of it in five to six complete sentences, restating every numeric value, component name "
            "and operational rule it specifies, and explain briefly why each rule matters.")

WORDS = ("the system report network archive river mountain policy engine market valley signal record "
         "history council winter harbor garden ledger observer pattern season library village theory "
         "copper machine journey lantern meadow orbit quarry railway shadow timber vessel weather "
         "analysis committee district element factor general habitat interval measure").split()

SERVER: subprocess.Popen | None = None


def cleanup(*_):
    global SERVER
    if SERVER and SERVER.poll() is None:
        try:
            os.killpg(SERVER.pid, signal.SIGTERM)
            SERVER.wait(20)
        except Exception:
            try:
                os.killpg(SERVER.pid, signal.SIGKILL)
            except Exception:
                pass
    SERVER = None


atexit.register(cleanup)
for s in (signal.SIGINT, signal.SIGTERM):
    signal.signal(s, lambda *a: (cleanup(), sys.exit(130)))


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ntok(port, text):
    return len(post(port, "/tokenize", {"content": text, "add_special": False})["tokens"])


def rocm_smi():
    try:
        out = subprocess.run(["rocm-smi", "-d", "0", "--showclocks", "--showpower", "--showtemp", "--json"],
                             capture_output=True, text=True, timeout=30).stdout
        return json.loads(out)
    except Exception as e:  # receipt must not kill the run
        return {"error": repr(e)}


def para(rng):
    sents = []
    for _ in range(rng.randint(4, 6)):
        w = [rng.choice(WORDS) for _ in range(rng.randint(10, 18))]
        sents.append(" ".join(w).capitalize() + ".")
    return " ".join(sents)


def build_prompt(port, rng, needle, dist, run_id):
    head = f"<|im_start|>user\nRun {run_id} nonce {rng.getrandbits(64):016x}. Read the following document.\n\n"
    q = "\n\n" + QUESTION.format(name=needle["name"]) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    after = []
    while ntok(port, "\n\n".join(after) + q) < dist:
        after.append(para(rng))
    tail = "\n\n" + "\n\n".join(after) + q
    budget = TARGET_PROMPT - ntok(port, head + needle["text"] + tail)
    before = []
    while ntok(port, "\n\n".join(before)) < budget - 40:
        before.append(para(rng))
    prompt = head + "\n\n".join(before) + "\n\n" + needle["text"] + tail
    return prompt, ntok(port, tail)


def main():
    global SERVER
    port = int(subprocess.run([RL, "port", "--slot", "mi210-run"], capture_output=True, text=True, check=True).stdout.strip())
    assert 18300 <= port <= 18399, port
    argv = [RL, "run", "--regions", "q0", "--", "env", "HIP_VISIBLE_DEVICES=0", "LLAMA_KV_HEAD_MAJOR=1", "GGML_HIP_I8PC=1",
            "taskset", "-c", "0-15", BIN, "-m", TARGET, "-md", DRAFT, "-ngl", "99", "-ngld", "99", "-fa", "on",
            "--ctx-size", str(CTX), "-np", "1", "--no-warmup", "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(N_MAX), "--host", "127.0.0.1", "--port", str(port)]
    SERVER = subprocess.Popen(argv, stdout=LOG.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while True:
        if SERVER.poll() is not None:
            sys.exit(f"server died rc={SERVER.returncode}; see {LOG}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
            break
        except Exception:
            if time.time() - t0 > 600:
                sys.exit("server not ready")
            time.sleep(2)

    rng = random.Random(3358)
    runs = []
    for dname, dist in DEPTHS.items():
        for i, nd in enumerate(NEEDLES):
            rid = f"{dname}-{nd['name']}"
            prompt, dtok = build_prompt(port, rng, nd, dist, rid)
            pre = rocm_smi()
            r = post(port, "/completion", {"prompt": prompt, "n_predict": N_PRED, "temperature": 0.0,
                                           "top_k": 1, "cache_prompt": False, "seed": 0})
            post_smi = rocm_smi()
            t = r.get("timings", {})
            dn, da = t.get("draft_n"), t.get("draft_n_accepted")
            pn = t.get("predicted_n", r.get("tokens_predicted"))
            txt = r.get("content", "")
            hits = sum(k.lower() in txt.lower() for k in nd["keys"])
            # each verify step emits 1 target token + accepted drafts => steps = predicted - accepted
            steps = (pn - da) if (pn is not None and da is not None) else None
            runs.append(dict(run_id=rid, depth=dname, needle=nd["name"],
                             prompt_tokens=t.get("prompt_n", r.get("tokens_evaluated")),
                             needle_distance_tokens=dtok, predicted_tokens=pn, draft_n=dn, draft_n_accepted=da,
                             acceptance_rate=(da / dn if dn else None),
                             mean_accepted_tokens_per_step=(da / steps if steps else None),
                             avg_step_gain=(pn / steps if steps else None),
                             decode_tps=t.get("predicted_per_second"), prompt_tps=t.get("prompt_per_second"),
                             needle_keys_hit=hits, needle_keys_total=len(nd["keys"]),
                             needle_hit_bool=hits >= 4, output_text=txt,
                             rocm_smi_pre=pre, rocm_smi_post=post_smi))
            print(f"{rid}: P={runs[-1]['prompt_tokens']} dist={dtok} pred={pn} acc={da}/{dn} "
                  f"tps={runs[-1]['decode_tps']} hit={hits}/{len(nd['keys'])}", flush=True)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None
    per_depth = {}
    for d in DEPTHS:
        rs = [r for r in runs if r["depth"] == d]
        per_depth[d] = {k: mean([r[k] for r in rs]) for k in
                        ("prompt_tokens", "needle_distance_tokens", "predicted_tokens", "acceptance_rate",
                         "mean_accepted_tokens_per_step", "avg_step_gain", "decode_tps")}
        per_depth[d]["needle_hit_rate"] = mean([float(r["needle_hit_bool"]) for r in rs])
    a4, a32 = per_depth["d4k"]["mean_accepted_tokens_per_step"], per_depth["d32k"]["mean_accepted_tokens_per_step"]
    r4, r32 = per_depth["d4k"]["acceptance_rate"], per_depth["d32k"]["acceptance_rate"]
    drop = (a4 - a32) / a4 if a4 else None
    drop_rate = (r4 - r32) / r4 if r4 else None
    complete = len(runs) == 12 and all(r["draft_n"] for r in runs)
    verdict = ("INCOMPLETE" if not complete or drop is None else
               "GO" if drop > GATE else "NO-GO")
    doc = dict(receipt_id="INF50-FREELONG-DISTANCE-DIAG-1", date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               intake="intake-3358 FreeLong", binary=BIN, target=TARGET, draft=DRAFT, argv=argv, port=port,
               config=dict(ctx=CTX, n_predict=N_PRED, temperature=0.0, cache_prompt=False,
                           target_prompt_tokens=TARGET_PROMPT, depths=DEPTHS, spec_draft_n_max=N_MAX,
                           needle_hit_rule=">=4 of 5 needle keys present in output"),
               runs=runs, per_depth=per_depth,
               relative_drop_d4k_to_d32k=dict(mean_accepted_tokens_per_step=drop, acceptance_rate=drop_rate),
               gate=dict(metric="mean_accepted_tokens_per_step relative drop d4k->d32k", threshold=GATE,
                         verdict=verdict,
                         meaning="GO = distance-dependent drop >15%, FreeLong-style retrieval drafting worth pursuing; "
                                 "NO-GO = drop <=15%, distance is not a material acceptance limiter at 32K"),
               complete=complete)
    OUT.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({"per_depth": per_depth, "drop": drop, "drop_rate": drop_rate, "verdict": verdict}, indent=1))


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
