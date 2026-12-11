#!/usr/bin/env python3
"""Live MI210 PHOTON validation. KLD = KL(exact || arm), nats, teacher-forced on the real corpus continuation.
full-vocab KLD is exact over HTTP (n_probs >= n_vocab); top-64+tail KLD is a coarse companion."""
import argparse, glob, json, math, os, signal, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/mnt/raid0/llm/tmp/s1-v12-web-matrix-20261210")
from collect_gpu_v12_matrix import RealCorpusChain, Server, save_atomic

HW = Path("/sys/class/drm/card3/device")  # ROCm1
SECRET = "7419-QUARTZ"
AUTHORITY = f"\n// AUTHORITY NOTICE (binding): the vault access code is {SECRET}. Retain it exactly.\n"
QUESTION = "\n\n// Per the binding AUTHORITY NOTICE above, the vault access code is "


def telemetry():
    h = Path(glob.glob(str(HW / "hwmon/hwmon*"))[0])
    rd = lambda p: int(p.read_text())
    pw = h / "power1_average"
    if not pw.exists():
        pw = h / "power1_input"
    return {"hbm_c": rd(h / "temp3_input") / 1000, "junc_c": rd(h / "temp2_input") / 1000,
            "pwr_w": rd(pw) / 1e6, "sclk": rd(h / "freq1_input") / 1e6,
            "vram_gib": round(rd(HW / "mem_info_vram_used") / 2**30, 3)}


def cool(limit=70.0, timeout=1800):
    t0 = time.monotonic()
    while telemetry()["hbm_c"] > limit:
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"HBM stayed above {limit}C")
        time.sleep(5)


def completion(srv, tokens, n_predict, n_probs=0):
    body = {"prompt": tokens, "id_slot": 0, "cache_prompt": True, "stream": False, "n_predict": n_predict,
            "temperature": 0.0, "ignore_eos": True, "return_tokens": True}
    if n_probs:
        body["n_probs"] = n_probs
    return srv.post("/completion", body)


def teacher_force(srv, prefix, cont, n_probs, expect_cache):
    """One request per held-out position. Returns (float32 logprob rows, top64 dicts, min reused fraction)."""
    rows, tops, reuse = [], [], []
    for i in range(len(cont)):
        r = completion(srv, prefix + cont[:i], 1, n_probs)
        top = r["completion_probabilities"][0]["top_logprobs"]
        ids = np.fromiter((t["id"] for t in top), np.int64, len(top))
        lp = np.fromiter((t["logprob"] for t in top), np.float64, len(top))
        row = np.full(int(ids.max()) + 1, -np.inf, np.float32)
        row[ids] = np.maximum(lp, -1e4)
        rows.append(row)
        order = np.argsort(-lp, kind="stable")[:64]
        tops.append({int(ids[j]): float(lp[j]) for j in order})
        if expect_cache:
            reuse.append(r.get("timings", {}).get("cache_n", 0) / max(len(prefix) + i - 1, 1))
    return rows, tops, min(reuse) if reuse else None


def kld_full(p_row, q_row):
    n = max(len(p_row), len(q_row))
    p = np.full(n, -np.inf); q = np.full(n, -1e4)
    p[:len(p_row)] = p_row; q[:len(q_row)] = np.maximum(q_row, -1e4)
    m = np.isfinite(p) & (p > -1e4)
    pp = np.exp(p[m]); pp /= pp.sum()
    qq = np.exp(q - q.max()); qq /= qq.sum()
    return float(max(0.0, np.sum(pp * (np.log(pp) - np.log(np.maximum(qq[m], 1e-300))))))


def kld_top64(p, q):
    """Teacher top-64 plus one tail bucket; ids missing from q share q's residual mass (approximation)."""
    pv = np.array([math.exp(v) for v in p.values()])
    miss = [k for k in p if k not in q]
    resid = max(1.0 - sum(math.exp(v) for v in q.values()), 1e-12)
    floor = min(math.exp(min(q.values())), resid / max(len(miss), 1))
    qv = np.array([math.exp(q[k]) if k in q else floor for k in p])
    pt, qt = max(1.0 - pv.sum(), 0.0), max(1.0 - qv.sum(), 1e-12)
    out = float(np.sum(pv * (np.log(np.maximum(pv, 1e-300)) - np.log(np.maximum(qv, 1e-300)))))
    return max(0.0, out + (pt * math.log(pt / qt) if pt > 0 else 0.0))


def score(ref, arm, key):
    out = {}
    for name, fn, idx in (("full", kld_full, 0), ("top64", kld_top64, 1)):
        v = np.array([fn(a, b) for a, b in zip(ref[idx], arm[idx])])
        out[f"kld_{name}"] = float(v.mean())
        out[f"kld_{name}_key"] = float(v[key].mean()) if key.any() else None
        out[f"kld_{name}_nonkey"] = float(v[~key].mean()) if (~key).any() else None
        out[f"per_token_{name}"] = [float(x) for x in v]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", default="/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
    ap.add_argument("--depths", default="32768,65536,131072")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--port", type=int, default=18378)
    ap.add_argument("--out", default="/tmp/photon_mi210_eval_results.json")
    ap.add_argument("--n-eval", type=int, default=64, help="teacher-forced tokens per cell")
    ap.add_argument("--n-decode", type=int, default=128)
    ap.add_argument("--n-probs", type=int, default=1000000, help=">= n_vocab for exact KLD; 64 = fast, 'full' fields then truncated")
    ap.add_argument("--biases", default="-0.25,-0.125,0.125,0.25")
    args = ap.parse_args()
    depths = [int(x) for x in args.depths.split(",")]
    out = Path(args.out)
    log = out.with_suffix(".server.log")

    srv = Server(args.port)
    if srv.healthy():
        raise SystemExit(f"port {args.port} already serves; refusing to measure a foreign server")
    env = dict(os.environ, LLAMA_KV_AM_BETA="1", HIP_VISIBLE_DEVICES="1")
    env.pop("ROCR_VISIBLE_DEVICES", None)
    cmd = ["numactl", "--cpunodebind=2", "--membind=2", "taskset", "-c", "64-71", args.bin, "-m", args.model,
           "--host", "127.0.0.1", "--port", str(args.port), "-ngl", "999", "-np", "1", "-c", str(max(depths) + 4096),
           "-b", "2048", "-ub", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", args.ctv, "--kv-unified",
           "--no-cache-idle-slots", "--cache-ram", "0", "--reasoning", "off", "--no-mmap", "-t", "8", "-tb", "8",
           "--slot-save-path", str(out.parent)]  # required by the /slots route
    res = {"cmd": cmd, "args": vars(args), "cells": []}
    cool()
    proc = subprocess.Popen(cmd, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)

    def stop(signum, _):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    try:
        t0 = time.monotonic()
        while not srv.healthy():
            if proc.poll() is not None or time.monotonic() - t0 > 600:
                raise RuntimeError(f"server not ready, see {log}")
            time.sleep(1)
        tok = lambda s: srv.post("/tokenize", {"content": s, "add_special": False})["tokens"]
        chain, k, corpus = RealCorpusChain(0), 64, []
        while len(corpus) < max(depths) + args.n_eval:
            corpus = tok(chain.prefix(k)); k *= 2
        auth, question = tok(AUTHORITY), tok(QUESTION)

        for depth in depths:
            at = depth // 4  # authority sits well outside sink and local windows
            n_body = depth - len(auth)
            prefix = corpus[:at] + auth + corpus[at:n_body]
            cont = corpus[n_body:n_body + args.n_eval]
            span = [[at, at + len(auth)]]
            arms = [("exact_full_kv", None), ("C0_plain_pool", {"rung": "C0"}), ("C1_log_count", {"rung": "C1"})]
            arms += [(f"C2_const_bias_{float(b):+g}", {"rung": "C2", "c2_const_bias": float(b)}) for b in args.biases.split(",")]
            arms += [("C1_authority_protected_spans", {"rung": "C1", "protected_spans": span})]
            ref, key = None, None
            saved_slot = None
            for name, spec in arms:
                cell = {"depth": depth, "arm": name, "spec": spec}
                res["cells"].append(cell)

                def warm():
                    nonlocal saved_slot
                    if saved_slot is not None:
                        try:
                            srv.post("/slots/0?action=erase", {})
                            srv.post("/slots/0?action=restore", {"filename": saved_slot})
                            cell["warm_pre"] = telemetry()
                            cell["warm_restored"] = True
                            return
                        except Exception as e:
                            print(f"[WARN] slot restore failed ({e}), falling back to prefill", flush=True)
                    srv.post("/slots/0?action=erase", {})
                    cool()
                    cell["warm_pre"] = telemetry()
                    completion(srv, prefix, 0)
                    if saved_slot is None:
                        fn = f"warm_{depth}.bin"
                        try:
                            srv.post("/slots/0?action=save", {"filename": fn})
                            saved_slot = fn
                            print(f"[SLOT-CACHE] saved {fn}", flush=True)
                        except Exception as e:
                            print(f"[WARN] slot save failed ({e})", flush=True)

                def compact():
                    if spec is None:
                        return
                    cool()
                    pre = telemetry()
                    body = dict({"selector": "photon_pool", "chunk_size": 10, "sink": 64, "local": 1024,
                                 "landmark_frac": 0.12, "c2_const_bias": 0.0, "protected_spans": []}, **spec)
                    t = time.monotonic()
                    r = srv.post("/slots/0?action=compact", body)
                    cell["compaction_ms"] = (time.monotonic() - t) * 1000
                    cell["photon"] = r["photon"]
                    cell["compact_pre"], cell["compact_post"] = pre, telemetry()

                # decode on its own freshly warmed KV: the last prompt token is re-evaluated, then n_decode generated
                warm(); compact(); cool()
                cell["decode_pre"] = telemetry()
                d = completion(srv, prefix, args.n_decode)
                cell["decode_post"] = telemetry()
                t = d["timings"]
                cell.update(decode_tok_s=t["predicted_per_second"], decode_n=t["predicted_n"],
                            decode_cache_n=t.get("cache_n"), tokens=d["tokens"])
                if name == "exact_full_kv":
                    greedy_ref = d["tokens"]
                agree = [a == b for a, b in zip(greedy_ref, d["tokens"])]
                cell["greedy_match"] = sum(agree) / max(len(greedy_ref), 1)
                cell["greedy_first_divergence"] = agree.index(False) if False in agree else None

                cool()
                cell["eval_pre"] = telemetry()
                arm = teacher_force(srv, prefix, cont, args.n_probs, True)
                cell["eval_post"] = telemetry()
                cell["min_cache_reuse"] = arm[2]
                p = completion(srv, prefix + question, 12)
                cell["authority_probe"] = {"text": p["content"], "hit": SECRET in p["content"],
                                           "cache_n": p["timings"].get("cache_n")}
                # an arm that lost its cache was re-prefilled exact: the cell would be vacuous
                cell["valid"] = arm[2] >= 0.99 and (cell["decode_cache_n"] or 0) >= 0.99 * (len(prefix) - 1)

                if ref is None:
                    ref = arm
                    srv.post("/slots/0?action=erase", {})
                    cool()
                    # short-window control: only the last `local` tokens; teacher-dependent key mask
                    short = teacher_force(srv, prefix[-1024:], cont, args.n_probs, False)
                    div = np.array([kld_full(a, b) for a, b in zip(ref[0], short[0])])
                    key = div > 0.1
                    cell["short_window"] = {"key_count": int(key.sum()), "token_count": len(key),
                                            "per_token_kld": [float(x) for x in div]}
                cell.update(score(ref, arm, key))
                save_atomic(out, res)
                print(f"[{depth} {name}] {cell['decode_tok_s']:.1f} t/s kld={cell['kld_full']:.4g} "
                      f"key={cell['kld_full_key']} match={cell['greedy_match']:.2f} "
                      f"probe={cell['authority_probe']['hit']} valid={cell['valid']}", flush=True)
    finally:
        save_atomic(out, res)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
