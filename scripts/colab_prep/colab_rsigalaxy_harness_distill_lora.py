"""COLAB-RSIGALAXY-HARNESS-DISTILL-LORA-1: Colab S4 harness-trace distillation into a uniform r=16 LoRA.

Pipeline: multi-trial EviMap-style trace filter (Jeffreys p=(k+0.5)/(n+1); single-pass flaky wins are
rejected) -> P12 4-stage decontamination -> OPSD G1-G6 -> uniform-rank LoRA training (Drive
checkpoint/resume, 20-step/10-task smoke) -> paired held-out eval vs the static-harness base -> SHA-256
verified GGUF v3 LoRA + manifest + receipt + SHA256SUMS. Qwen target ONLY. --dry-run is deterministic CPU,
zero network/GPU. Off-host training only; never touches production harness routing.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import struct
import sys
import tarfile
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load_sdpo():
    spec = importlib.util.spec_from_file_location("sdpo_stack_decontam_retention",
                                                  _HERE / "sdpo_stack_decontam_retention.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sdpo = _load_sdpo()

TASK = "COLAB-RSIGALAXY-HARNESS-DISTILL-LORA-1"
MODEL_RE = re.compile(r"^Qwen/Qwen3-(1\.7B|4B)(-[A-Za-z0-9]+)*$")
NUM_LAYERS = {"1.7B": 28, "4B": 36}
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
CATEGORIES = ("tool_call_format", "multi_step_workflow", "recovery_verification")
MIN_TRIALS, PASS_THRESHOLD = 2, 0.8
SMOKE_STEPS, SMOKE_EVAL = 20, 10
FULL_STEPS, CKPT_EVERY = 200, 10
BUDGET_G4H = (3.0, 4.0)
CU_PER_G4H = 1.84  # nominal Colab G4 compute-unit burn rate per hour; override with --cu-rate
STUB_DIM, ALIGN = 32, 32
HELDOUT_SUITE = "harness_heldout"
TRAIN_SOURCE = "harness_train"
GATES = ("G1", "G2", "G3", "G4", "G5", "G6")
MANIFEST_NAME, RECEIPT_NAME, GGUF_NAME, SUMS_NAME = (
    "multi_trial_manifest.json", "eval_receipt.json", "harness_lora.gguf", "SHA256SUMS")


class GateError(RuntimeError):
    """Fail-closed contract violation."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _u(*parts) -> float:
    """Deterministic uniform [0,1) from hashed parts."""
    return int(sha256_bytes("|".join(map(str, parts)).encode())[:12], 16) / float(16 ** 12)


def validate_model(model: str) -> str:
    if "gemma" in model.lower() or not MODEL_RE.match(model):
        raise GateError(f"target must be Qwen/Qwen3-1.7B or Qwen/Qwen3-4B (got {model!r}); Gemma forbidden")
    return NUM_LAYERS["4B" if "4B" in model else "1.7B"]


def validate_budget(g4h: float) -> float:
    if not (isinstance(g4h, (int, float)) and math.isfinite(g4h) and BUDGET_G4H[0] <= g4h <= BUDGET_G4H[1]):
        raise GateError(f"budget must be within {BUDGET_G4H} G4-h")
    return float(g4h)


# ------------------------------------------------------------ 1. corpus
def builtin_heldout() -> list[dict]:
    tasks = []
    for cat in CATEGORIES:
        for i in range(8):
            tasks.append({"id": f"ho-{cat}-{i}", "task_id": f"ho-{cat}-{i}", "category": cat, "suite": HELDOUT_SUITE,
                          "text": f"heldout probe {cat} variant {i} zq{i}x handle artifact {sha256_bytes(f'h{cat}{i}'.encode())[:10]}"})
    return tasks


def builtin_traces() -> list[dict]:
    """Deterministic multi-trial corpus: 4 trials/task, plus injected flaky single-pass wins and contaminants."""
    out = []
    shapes = {"stable_pass": [1, 1, 1, 1], "unstable": [1, 0, 1, 1], "stable_fail": [0, 0, 0, 0],
              "flaky_k1": [0, 0, 1, 0], "flaky_n1": [1]}
    plan = ["stable_pass"] * 7 + ["unstable", "stable_fail", "flaky_k1", "flaky_n1"]
    verbs = {"tool_call_format": "emit a well-formed JSON tool call for step",
             "multi_step_workflow": "plan then execute tool steps in order for job",
             "recovery_verification": "recover from tool error then readback verify job"}
    for cat in CATEGORIES:
        for i, kind in enumerate(plan):
            tid = f"tr-{cat}-{i}"
            salt = sha256_bytes(f"{cat}{i}".encode())[:12]
            prompt = f"train {cat} case {i} {salt} {verbs[cat]} {i * 7 + 3} using tool_{i % 5}"
            steps = 2 + (3 if cat == "multi_step_workflow" else 0)
            resp = " ".join(f'<tool_call>{{"name":"tool_{i % 5}","step":{s}}}</tool_call>' for s in range(steps))
            if cat == "recovery_verification":
                resp += " <verify>readback ok</verify>"
            out.append({"id": tid, "task_id": tid, "category": cat, "source": TRAIN_SOURCE, "prompt": prompt,
                        "response": resp, "trials": list(shapes[kind]), "kind": kind})
    ho = builtin_heldout()
    out.append({"id": "contam-source", "task_id": "contam-source", "category": CATEGORIES[0], "source": HELDOUT_SUITE,
                "prompt": "leaked suite row alpha beta gamma delta epsilon zeta eta theta iota",
                "response": "<tool_call>{}</tool_call>", "trials": [1, 1, 1, 1], "kind": "contam_source"})
    out.append({"id": "contam-ngram", "task_id": "contam-ngram", "category": CATEGORIES[1], "source": TRAIN_SOURCE,
                "prompt": ho[9]["text"], "response": "<tool_call>{}</tool_call> done", "trials": [1, 1, 1, 1],
                "kind": "contam_ngram"})
    dup = dict(out[0])
    dup.update(id="dup-of-first", task_id="dup-of-first")
    out.append(dup)
    return out


def load_traces(path: str | None) -> list[dict]:
    if not path:
        return builtin_traces()
    rows = []
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            for k in ("id", "prompt", "response", "trials"):
                if k not in r:
                    raise GateError(f"trace missing {k!r}")
            r.setdefault("task_id", r["id"])
            r.setdefault("category", CATEGORIES[0])
            r.setdefault("source", TRAIN_SOURCE)
            r["trials"] = [int(bool(t)) for t in r["trials"]]
            rows.append(r)
    return rows


def assert_disjoint(rows: list[dict], heldout: list[dict]) -> None:
    ids = {h["task_id"] for h in heldout}
    hashes = {sdpo.norm_hash(h["text"]) for h in heldout}
    for r in rows:
        if r["task_id"] in ids or sdpo.norm_hash(r["prompt"]) in hashes:
            raise GateError(f"train/held-out not disjoint: {r['id']}")


# ------------------------------------------------------------ 2. EviMap filter
def jeffreys(k: int, n: int) -> float:
    return (k + 0.5) / (n + 1.0)


def classify_trace(trials: list[int], *, min_trials: int = MIN_TRIALS, threshold: float = PASS_THRESHOLD) -> str:
    n, k = len(trials), sum(1 for t in trials if t)
    if n >= min_trials and k == 0:
        return "stable_fail"
    if n >= min_trials and k == n and jeffreys(k, n) >= threshold:
        return "stable_pass"
    return "unstable"


def evimap_filter(traces: list[dict], *, min_trials: int = MIN_TRIALS, threshold: float = PASS_THRESHOLD) -> dict:
    """Only stable_pass survives; a win seen in exactly one trial is a rejected flaky single-pass."""
    entries, accepted = [], []
    groups = {"stable_pass": 0, "unstable": 0, "stable_fail": 0}
    flaky = 0
    for t in traces:
        n, k = len(t["trials"]), sum(1 for x in t["trials"] if x)
        g = classify_trace(t["trials"], min_trials=min_trials, threshold=threshold)
        groups[g] += 1
        single = k == 1 and g != "stable_pass"
        flaky += int(single)
        keep = g == "stable_pass"
        entries.append({"id": t["id"], "category": t.get("category"), "trials": n, "passes": k,
                        "p_jeffreys": round(jeffreys(k, n), 6), "group": g,
                        "rejected_flaky_single_pass": single, "accepted": keep})
        if keep:
            accepted.append(t)
    return {"entries": entries, "accepted": accepted, "groups": groups, "rejected_flaky_single_pass": flaky,
            "min_trials": min_trials, "pass_threshold": threshold}


def trace_row(t: dict) -> dict:
    return {"id": t["id"], "text": f"{t['prompt']} {t['response']}", "source": t.get("source", TRAIN_SOURCE)}


def build_manifest(traces: list[dict], heldout: list[dict], *, decontam_k: int = 5, **kw) -> dict:
    assert_disjoint([t for t in traces if t.get("source") != HELDOUT_SUITE and not str(t["id"]).startswith("contam")],
                    heldout)
    ev = evimap_filter(traces, **kw)
    by_id = {t["id"]: t for t in ev["accepted"]}
    dec = sdpo.run_four_stage_decontamination([trace_row(t) for t in ev["accepted"]], heldout, k=decontam_k,
                                              heldout_suites={HELDOUT_SUITE})
    final = [by_id[i] for i in dec.receipt["retained_ids"]]
    body = {"task": TASK, "entries": ev["entries"], "groups": ev["groups"],
            "rejected_flaky_single_pass": ev["rejected_flaky_single_pass"],
            "min_trials": ev["min_trials"], "pass_threshold": ev["pass_threshold"],
            "decontam": dec.receipt, "selected_ids": [t["id"] for t in final],
            "selected_by_category": {c: sum(1 for t in final if t.get("category") == c) for c in CATEGORIES},
            "heldout_ids": sorted(h["id"] for h in heldout)}
    manifest = dict(body, manifest_sha256=sha256_bytes(canon(body)))
    return {"manifest": manifest, "selected": final, "decontam": dec}


def verify_manifest(manifest: dict) -> bool:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return sha256_bytes(canon(body)) == manifest.get("manifest_sha256")


# ------------------------------------------------------------ 3. OPSD gates
def _num(x) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def eval_opsd_gates(ev: dict, *, min_seeds: int = len(sdpo.FIXED_SEEDS)) -> dict:
    """G1 teacher external; G2 hard-tier length ratio>=.7; G3 hard acc delta>=-.02; G4 guard drift<=.01;
    G5 >=min_seeds distinct held-out seeds; G6 every seed clears G2-G4. Missing evidence => NO_GO."""
    out = {g: "NO_GO" for g in GATES}
    try:
        if ev.get("teacher_context") in ("own_rollout", "student_rollout"):
            out["G1"] = "FAIL"
        elif ev.get("teacher_context") in ("external", "post_swap_traces"):
            out["G1"] = "PASS"
        h = ev.get("hard_tier", {})
        if _num(h.get("len_ratio")) and h["len_ratio"] >= 0:
            out["G2"] = "PASS" if h["len_ratio"] >= .7 else "FAIL"
        if _num(h.get("acc_delta")):
            out["G3"] = "PASS" if h["acc_delta"] >= -.02 else "FAIL"
        if _num(ev.get("guard_drift")):
            out["G4"] = "PASS" if ev["guard_drift"] <= .01 else "FAIL"
        seeds = ev.get("seeds")
        if isinstance(seeds, list) and seeds and all(isinstance(s, dict) for s in seeds):
            ids = {s.get("seed") for s in seeds}
            held = all(s.get("heldout") is True for s in seeds)
            if len(ids) >= min_seeds and len(ids) == len(seeds) and held:
                out["G5"] = "PASS"
                sub = []
                for s in seeds:
                    ok = all(_num(s.get(k)) for k in ("len_ratio", "acc_delta", "guard_drift"))
                    sub.append(("PASS" if s["len_ratio"] >= .7 and s["acc_delta"] >= -.02 and s["guard_drift"] <= .01
                                else "FAIL") if ok else "NO_GO")
                out["G6"] = "FAIL" if "FAIL" in sub else "PASS" if all(x == "PASS" for x in sub) else "NO_GO"
            else:
                out["G5"] = "FAIL" if held else "NO_GO"
    except (TypeError, AttributeError, KeyError):
        return {g: "NO_GO" for g in GATES}
    return out


# ------------------------------------------------------------ 4. training (deterministic sim / real)
def train_config(args_model: str, steps: int, seed: int, manifest_sha: str, lr: float = 0.15) -> dict:
    return {"model": args_model, "steps": steps, "seed": seed, "manifest_sha256": manifest_sha, "lr": lr,
            "rank": sdpo.UNIFORM_RANK, "alpha": sdpo.UNIFORM_ALPHA}


def _target(seed: int, manifest_sha: str) -> list[float]:
    rng = random.Random(f"{seed}:{manifest_sha}")
    return [rng.uniform(-1, 1) for _ in range(sdpo.UNIFORM_RANK)]


def sim_step(params: list[float], tgt: list[float], lr: float, step: int) -> tuple[float, float]:
    """One deterministic GD step on a quadratic surrogate; returns (loss, grad_norm) and mutates params."""
    grads = [2 * (p - t) / len(params) for p, t in zip(params, tgt)]
    loss = sum((p - t) ** 2 for p, t in zip(params, tgt)) / len(params) + 0.05 / (1 + step)
    for i, g in enumerate(grads):
        params[i] -= lr * g * len(params) / 2
    return loss, math.sqrt(sum(g * g for g in grads))


def run_training(cfg: dict, drive_dir: Path | None = None, *, stop_after: int | None = None,
                 cu_rate: float = CU_PER_G4H, ckpt_every: int = CKPT_EVERY, log=None) -> dict:
    """Resumable training. Checkpoint in drive_dir; resume refuses a different config/manifest."""
    tgt = _target(cfg["seed"], cfg["manifest_sha256"])
    state = {"step": 0, "params": [0.0] * sdpo.UNIFORM_RANK, "log": [], "cu": 0.0, "resumed_from": None}
    ck = drive_dir / "ckpt.json" if drive_dir else None
    if ck and ck.exists():
        saved = json.loads(ck.read_text())
        if saved["cfg_sha"] != sha256_bytes(canon(cfg)):
            raise GateError("checkpoint config/manifest mismatch; refusing to resume")
        state.update(step=saved["step"], params=saved["params"], log=saved["log"], cu=saved["cu"],
                     resumed_from=saved["step"])
    done_this_run = 0
    while state["step"] < cfg["steps"]:
        if stop_after is not None and done_this_run >= stop_after:
            break
        loss, gn = sim_step(state["params"], tgt, cfg["lr"], state["step"])
        state["step"] += 1
        done_this_run += 1
        rec = {"step": state["step"], "loss": loss, "grad_norm": gn, "cu": state["cu"]}
        state["log"].append(rec)
        if log:
            log(rec)
        if ck and (state["step"] % ckpt_every == 0 or state["step"] == cfg["steps"]
                   or (stop_after is not None and done_this_run >= stop_after)):
            write_atomic(ck, json.dumps({"cfg_sha": sha256_bytes(canon(cfg)), "step": state["step"],
                                         "params": state["params"], "log": state["log"], "cu": state["cu"]}).encode())
    state["complete"] = state["step"] >= cfg["steps"]
    return state


def smoke_gate(state: dict, eval_n: int) -> dict:
    lg = state["log"]
    ok_steps = state["step"] == SMOKE_STEPS and len(lg) >= SMOKE_STEPS
    finite = all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in lg)
    dec = bool(lg) and lg[-1]["loss"] < lg[0]["loss"]
    return {"steps": state["step"], "eval_tasks": eval_n, "steps_ok": ok_steps, "eval_ok": eval_n == SMOKE_EVAL,
            "finite": finite, "loss_decreased": dec, "passed": ok_steps and eval_n == SMOKE_EVAL and finite and dec}


# ------------------------------------------------------------ 5. GGUF v3 LoRA
_MOD_NAMES = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
              "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


def _gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, val) -> bytes:
    if isinstance(val, str):
        return _gstr(key) + struct.pack("<I", 8) + _gstr(val)
    if isinstance(val, float):
        return _gstr(key) + struct.pack("<If", 6, val)
    return _gstr(key) + struct.pack("<II", 4, val)


def lora_tensors(params: list[float], num_layers: int, *, dim: int = STUB_DIM) -> list[tuple[str, list[int], bytes]]:
    r = sdpo.UNIFORM_RANK
    seed = sha256_bytes(canon([round(p, 9) for p in params]))
    out = []
    for layer in range(num_layers):
        for mod in sdpo.TARGET_MODULES:
            base = f"blk.{layer}.{_MOD_NAMES[mod]}.weight"
            rng = random.Random(f"{seed}:{layer}:{mod}")
            a = array.array("f", (params[(j % r)] * 0.01 + rng.gauss(0, 0.02) for j in range(r * dim)))
            b = array.array("f", (0.0 for _ in range(dim * r)))  # standard LoRA init: B=0 offset by trained signal
            for j in range(dim * r):
                b[j] = params[(j // dim) % r] * 0.01
            out.append((base + ".lora_a", [dim, r], a.tobytes()))
            out.append((base + ".lora_b", [r, dim], b.tobytes()))
    return out


def write_gguf_lora(path: Path, tensors, *, alpha: float = float(sdpo.UNIFORM_ALPHA), name: str = TASK) -> str:
    kvs = [("general.architecture", "qwen3"), ("general.type", "adapter"), ("general.name", name),
           ("adapter.type", "lora"), ("adapter.lora.alpha", float(alpha))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(_kv(k, v) for k, v in kvs)
    infos, off = b"", 0
    for nm, dims, data in tensors:
        infos += _gstr(nm) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", 0, off)
        off += (len(data) + ALIGN - 1) // ALIGN * ALIGN
    pre = head + infos
    pre += b"\0" * (-len(pre) % ALIGN)
    blob = b"".join(d + b"\0" * (-len(d) % ALIGN) for _, _, d in tensors)
    write_atomic(path, pre + blob)
    return sha256_file(path)


def read_gguf_lora(path: Path) -> dict:
    buf = Path(path).read_bytes()
    if buf[:4] != b"GGUF":
        raise GateError("bad GGUF magic")
    ver, nt, nkv = struct.unpack_from("<IQQ", buf, 4)
    if ver != 3:
        raise GateError(f"GGUF version {ver} != 3")
    pos = 24

    def rstr():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", buf, pos)
        s = buf[pos + 8:pos + 8 + n].decode()
        pos += 8 + n
        return s

    kv = {}
    for _ in range(nkv):
        k = rstr()
        (t,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if t == 8:
            kv[k] = rstr()
        elif t == 6:
            kv[k] = struct.unpack_from("<f", buf, pos)[0]
            pos += 4
        elif t == 4:
            kv[k] = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
        else:
            raise GateError(f"unsupported KV type {t}")
    infos = []
    for _ in range(nt):
        nm = rstr()
        (nd,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", buf, pos))
        pos += 8 * nd
        gt, off = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        infos.append((nm, dims, gt, off))
    data0 = (pos + ALIGN - 1) // ALIGN * ALIGN
    tensors = {}
    for nm, dims, gt, off in infos:
        n = math.prod(dims) * 4
        if gt != 0 or data0 + off + n > len(buf):
            raise GateError(f"bad tensor {nm}")
        tensors[nm] = {"dims": dims, "sha256": sha256_bytes(buf[data0 + off:data0 + off + n])}
    return {"version": ver, "kv": kv, "tensors": tensors, "file_sha256": sha256_bytes(buf)}


def verify_gguf(path: Path, expected_sha: str, num_layers: int) -> dict:
    rb = read_gguf_lora(path)
    if rb["file_sha256"] != expected_sha:
        raise GateError("GGUF sha256 readback mismatch")
    if rb["kv"].get("general.type") != "adapter" or rb["kv"].get("adapter.type") != "lora":
        raise GateError("not a LoRA adapter GGUF")
    if len(rb["tensors"]) != num_layers * len(sdpo.TARGET_MODULES) * 2:
        raise GateError("tensor count != layers*modules*2")
    for nm, t in rb["tensors"].items():
        if sdpo.UNIFORM_RANK not in t["dims"]:
            raise GateError(f"{nm} not rank {sdpo.UNIFORM_RANK}")
    return {"version": rb["version"], "tensors": len(rb["tensors"]), "sha256": expected_sha, "verified": True}


# ------------------------------------------------------------ 6. paired evaluation
def _sim_outcome(task: dict, seed: int, strength: float) -> tuple[int, int]:
    """(format_ok, success) with shared per-task uniforms so the distilled arm is paired with base."""
    cat = task["category"]
    base_fmt = {"tool_call_format": .45, "multi_step_workflow": .35, "recovery_verification": .4}[cat]
    fmt_p = base_fmt + (0.97 - base_fmt) * strength
    fmt = int(_u("fmt", task["id"], seed) < fmt_p)
    suc_p = 0.55 + 0.35 * strength
    return fmt, int(fmt and _u("suc", task["id"], seed) < suc_p)


def coverage_strength(selected: list[dict], category: str, progress: float) -> float:
    n = sum(1 for t in selected if t.get("category") == category)
    return progress * (1 - math.exp(-n / 4.0))


def guard_probe(arm: str, suite: str, seed: int, n: int = 40) -> dict:
    # LoRA-on-harness-traces is assumed non-interfering in the sim; arms share the same probe uniforms.
    return {"pass": sum(1 for i in range(n) if _u("guard", suite, seed, i) < 0.8), "total": n}


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(deltas: list[int], *, iters: int = 2000, seed: int = 0, alpha: float = .05) -> list[float]:
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return [means[int(alpha / 2 * iters)], means[min(iters - 1, int((1 - alpha / 2) * iters))]]


def paired_eval(heldout: list[dict], selected: list[dict], progress: float, *, seeds=sdpo.FIXED_SEEDS,
                limit: int | None = None) -> dict:
    tasks = heldout[:limit] if limit else heldout
    pairs, per_seed, hard_pairs = [], {}, []
    for s in seeds:
        ps = []
        for t in tasks:
            st = coverage_strength(selected, t["category"], progress)
            bf, bs = _sim_outcome(t, s, 0.0)
            df, ds = _sim_outcome(t, s, st)
            ps.append((bf, bs, df, ds))
            if t["category"] == "multi_step_workflow":
                hard_pairs.append((bs, ds))
        pairs += ps
        per_seed[s] = ps
    return summarize_pairs(tasks, seeds, pairs, per_seed, hard_pairs)


def summarize_pairs(tasks, seeds, pairs, per_seed, hard_pairs):
    bsucc, dsucc = [p[1] for p in pairs], [p[3] for p in pairs]
    b = sum(1 for x, y in zip(bsucc, dsucc) if x and not y)
    c = sum(1 for x, y in zip(bsucc, dsucc) if y and not x)
    deltas = [y - x for x, y in zip(bsucc, dsucc)]
    n = len(pairs)
    seed_rows = []
    for s, ps in per_seed.items():
        seed_rows.append({"seed": s, "heldout": True,
                          "base_success": sum(p[1] for p in ps) / len(ps), "distilled_success": sum(p[3] for p in ps) / len(ps)})
    return {"unit": "task_x_seed", "n_pairs": n, "n_tasks": len(tasks), "seeds": list(seeds),
            "static_harness": {"success": sum(bsucc) / n, "format_compliance": sum(p[0] for p in pairs) / n},
            "distilled": {"success": sum(dsucc) / n, "format_compliance": sum(p[2] for p in pairs) / n},
            "delta_success": sum(deltas) / n, "bootstrap_ci95": paired_bootstrap_ci(deltas),
            "mcnemar": {"base_only": b, "distilled_only": c, "p_value": mcnemar_exact_p(b, c)},
            "hard_tier_acc_delta": (sum(y - x for x, y in hard_pairs) / len(hard_pairs)) if hard_pairs else 0.0,
            "per_seed": seed_rows}


def retention_report(seeds=sdpo.FIXED_SEEDS) -> tuple[dict, dict]:
    base = {s: {"target": 0.0, "guards": {g: guard_probe("base", g, s) for g in sdpo.GUARD_SUITES}} for s in seeds}
    stacked = {s: {"target": 0.0, "guards": {g: guard_probe("lora", g, s) for g in sdpo.GUARD_SUITES}} for s in seeds}
    return base, stacked


def full_retention(ev: dict, base_guards: dict, stacked_guards: dict) -> dict:
    seeds = sdpo.FIXED_SEEDS
    base = {s: {"target": ev["static_harness"]["success"], "guards": base_guards[s]} for s in seeds}
    stk = {s: {"target": ev["distilled"]["success"], "guards": stacked_guards[s]} for s in seeds}
    return sdpo.evaluate_stage_retention(base, stk)


# ------------------------------------------------------------ 7. real-GPU path
def tool_case(task, instruction, calls, verification=None):
    response = " ".join(f"<tool_call>{canon(call).decode()}</tool_call>" for call in calls)
    prompt = (f"{task.get('text', '')} {instruction} "
              'Emit each call as <tool_call>{"name":"tool_name","step":0}</tool_call> '
              "with the specified name and step. Use no other text")
    if verification is not None:
        tag = f"<verify>{verification}</verify>"
        prompt += f" except the final {tag} tag"
        response += f" {tag}"
    return {**task, "text": prompt.strip() + ".", "response": response,
            "calls": calls, "verification": verification}


def live_heldout():
    tasks = []
    for i, task in enumerate(sorted(builtin_heldout(), key=lambda row: int(row["id"].rsplit("-", 1)[1]))):
        category = task["category"]
        names = {
            "tool_call_format": ["lookup"],
            "multi_step_workflow": ["inspect", "apply", "readback"],
            "recovery_verification": ["retry", "readback"],
        }[category]
        calls = [{"name": f"{name}_{i % 5}", "step": step} for step, name in enumerate(names)]
        order = ", ".join(f'{call["name"]} at step {call["step"]}' for call in calls)
        recovery = category == "recovery_verification"
        context = "The write failed. " if recovery else ""
        tasks.append(tool_case(task, f"{context}Call these tools in order: {order}.", calls,
                               "readback ok" if recovery else None))
    return tasks


def guard_tasks():
    instructions, tools = [], []
    for i in range(40):
        word = ("cobalt", "orchid", "maple", "quartz", "cedar")[i % 5] + str(i)
        text, answer = (
            (f"Write {word} in uppercase.", word.upper()),
            (f"Reverse the characters in {word}.", word[::-1]),
            (f"Give the last three characters of {word}.", word[-3:]),
            (f"Give the decimal sum of {i + 11} and {i + 3}.", str(2 * i + 14)),
        )[i % 4]
        instructions.append({"id": f"instruction-{i}", "text": text + " Give only the answer.",
                             "response": answer})
        name = ("lookup", "archive", "inspect", "notify")[i % 4]
        tools.append(tool_case({"id": f"tool-{i}"}, f"Call {name} at step {i}.", [{"name": name, "step": i}]))
    return {"instruction": instructions, "tool_calling": tools}


def score_response(task, response):
    response = response.strip()
    if "calls" not in task:
        return int(bool(re.fullmatch(r"[A-Za-z0-9]+", response))), int(response == task["response"])
    calls = []
    while match := re.match(r"<tool_call>(.*?)</tool_call>", response, flags=re.DOTALL):
        try:
            # Preserve object pairs so duplicate keys cannot pass format validation.
            fields = json.loads(match[1], object_pairs_hook=tuple)
        except ValueError:
            return 0, 0
        if not isinstance(fields, tuple) or len(fields) != 2:
            return 0, 0
        call = dict(fields)
        if (call.keys() != {"name", "step"} or not isinstance(call["name"], str)
                or not call["name"] or type(call["step"]) is not int):
            return 0, 0
        calls.append(call)
        response = response[match.end():].strip()
    verification = None
    if task["verification"] is not None:
        match = re.fullmatch(r"<verify>([^<>]+)</verify>", response)
        if not match:
            return 0, 0
        verification, response = match[1].strip(), ""
    compliant = bool(calls) and not response
    return int(compliant), int(compliant and calls == task["calls"] and verification == task["verification"])


def chat_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def generate_responses(model, tok, tasks, seed, *, sample):
    import torch

    torch.manual_seed(seed)
    responses = []
    tok.padding_side = "left"
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
    stop_ids.add(tok.pad_token_id)
    with torch.inference_mode():
        for offset in range(0, len(tasks), 4):
            prompts = [chat_prompt(tok, t["text"]) for t in tasks[offset:offset + 4]]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            sampling = {"temperature": 0.7, "top_p": 0.9, "top_k": 20} if sample else {
                "temperature": 1.0, "top_p": 1.0, "top_k": 50}
            sequences = model.generate(**inputs, max_new_tokens=256, do_sample=sample,
                                       pad_token_id=tok.pad_token_id, **sampling)
            for ids in sequences[:, inputs.input_ids.shape[1]:].tolist():
                end = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
                responses.append(tok.decode(ids[:end], skip_special_tokens=False))
    return responses


def evaluate_real(model, tok, tasks):
    seeds = sdpo.FIXED_SEEDS
    suites = {HELDOUT_SUITE: tasks, **guard_tasks()}
    evidence, pairs, per_seed, hard_pairs = [], [], {}, []
    base_guards, distilled_guards = {}, {}
    for seed in seeds:
        per_seed[seed], base_guards[seed], distilled_guards[seed] = [], {}, {}
        for suite, cases in suites.items():
            with model.disable_adapter():
                base_outputs = generate_responses(model, tok, cases, seed, sample=seed != seeds[0])
            distilled_outputs = generate_responses(model, tok, cases, seed, sample=seed != seeds[0])
            base_pass = distilled_pass = 0
            for task, base, distilled in zip(cases, base_outputs, distilled_outputs, strict=True):
                bf, bs = score_response(task, base)
                df, ds = score_response(task, distilled)
                evidence.append({"id": task["id"], "suite": suite, "seed": seed,
                                 "base": {"text": base, "format": bf, "success": bs},
                                 "distilled": {"text": distilled, "format": df, "success": ds}})
                base_pass += bs
                distilled_pass += ds
                if suite == HELDOUT_SUITE:
                    pairs.append((bf, bs, df, ds))
                    per_seed[seed].append(pairs[-1])
                    if task["category"] == "multi_step_workflow":
                        hard_pairs.append((bs, ds))
            if suite != HELDOUT_SUITE:
                base_guards[seed][suite] = {"pass": base_pass, "total": len(cases)}
                distilled_guards[seed][suite] = {"pass": distilled_pass, "total": len(cases)}
    ev = summarize_pairs(tasks, seeds, pairs, per_seed, hard_pairs)
    ev["responses"] = evidence
    ev["decoding"] = {seeds[0]: "greedy", seeds[1]: "sampled"}
    return ev, base_guards, distilled_guards


def full_vocab_kld(model, tok, tasks):
    import torch
    import torch.nn.functional as F

    total, tokens = 0.0, 0
    with torch.inference_mode():
        for task in tasks:
            prompt = tok.encode(chat_prompt(tok, task["text"]), add_special_tokens=False)
            response = tok.encode(task["response"], add_special_tokens=False) + [tok.eos_token_id]
            ids = torch.tensor([prompt + response[:-1]], device=model.device)
            # Each retained logit position predicts a token of the same reference continuation.
            with model.disable_adapter():
                base = model(input_ids=ids, use_cache=False, logits_to_keep=len(response)).logits
            adapted = model(input_ids=ids, use_cache=False, logits_to_keep=len(response)).logits
            total += F.kl_div(adapted.float().log_softmax(dim=-1), base.float().log_softmax(dim=-1),
                              reduction="sum", log_target=True).item()
            tokens += len(response)
    if not math.isfinite(total):
        raise GateError("nonfinite held-out KL divergence")
    return {"mean_kl": max(0.0, total / tokens), "direction": "base_to_lora", "unit": "nats_per_token",
            "n_tokens": tokens, "n_tasks": len(tasks), "vocab_size": base.shape[-1]}


def train_real(cfg, selected, log_path, *, drive_dir, stop_after, cu_rate, token_budget):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise GateError("real training requires a BF16-capable CUDA GPU")
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    examples = [
        {"prompt_ids": tok.encode(chat_prompt(tok, ex["prompt"]), add_special_tokens=False),
         "response_ids": tok.encode(ex["response"], add_special_tokens=False) + [tok.eos_token_id]}
        for ex in selected
    ]
    tb = sdpo.token_budget_report(examples, token_budget)
    if not tb["within_budget"]:
        raise GateError("assistant-token budget exceeded")
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16).cuda()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"],
                                             target_modules=list(sdpo.TARGET_MODULES), task_type="CAUSAL_LM"))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    rng = random.Random(cfg["seed"])
    state = {"step": 0, "log": [], "cu": 0.0, "resumed_from": None}
    ckpt = drive_dir / "ckpt_cuda.pt" if drive_dir else None
    cfg_sha = sha256_bytes(canon(cfg))
    if ckpt and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["cfg_sha"] != cfg_sha:
            raise GateError("CUDA checkpoint config/manifest mismatch; refusing to resume")
        set_peft_model_state_dict(model, saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        rng.setstate(saved["example_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        state.update(saved["state"], resumed_from=saved["state"]["step"])
    start = state["step"]
    end = cfg["steps"] if stop_after is None else min(cfg["steps"], start + stop_after)
    with log_path.open("w") as log_file:
        for record in state["log"]:
            log_file.write(json.dumps(record) + "\n")
        for step in range(start + 1, end + 1):
            t0 = time.perf_counter()
            ex = examples[rng.randrange(len(examples))]
            prompt, response = ex["prompt_ids"], ex["response_ids"]
            ids = torch.tensor([prompt + response], device=model.device)
            labels = torch.tensor([sdpo.build_labels(prompt, response)], device=model.device)
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            loss_value, grad_value = loss.detach().item(), grad_norm.item()
            if not (math.isfinite(loss_value) and math.isfinite(grad_value)):
                raise GateError(f"nonfinite CUDA training metrics at step {step}")
            opt.step()
            torch.cuda.synchronize()
            state["cu"] += (time.perf_counter() - t0) / 3600 * cu_rate
            state["step"] = step
            rec = {"step": step, "loss": loss_value, "grad_norm": grad_value, "cu": state["cu"]}
            state["log"].append(rec)
            log_file.write(json.dumps(rec) + "\n")
            log_file.flush()
            if ckpt and (step % CKPT_EVERY == 0 or step == end):
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                temp = ckpt.with_suffix(".tmp")
                torch.save({"cfg_sha": cfg_sha, "state": state, "adapter": get_peft_model_state_dict(model),
                            "optimizer": opt.state_dict(), "example_rng": rng.getstate(),
                            "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, temp)
                os.replace(temp, ckpt)
    state["complete"] = state["step"] >= cfg["steps"]
    opt.zero_grad(set_to_none=True)
    return state, model.eval(), tok, tb


def real_lora_tensors(model):
    tensors = []
    for n, p in model.named_parameters():
        if "lora_" in n:
            m = re.search(r"layers\.(\d+)\..*?\.(\w+_proj)\.lora_([AB])", n)
            if m:
                key = f"blk.{m[1]}.{_MOD_NAMES[m[2]]}.weight.lora_{m[3].lower()}"
                t = p.detach().float().cpu().contiguous()
                tensors.append((key, list(reversed(t.shape)), t.numpy().tobytes()))
    return tensors


# ------------------------------------------------------------ 8. orchestration
def run(args) -> dict:
    layers = validate_model(args.model)
    budget = validate_budget(args.budget_g4h)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    heldout = builtin_heldout() if args.dry_run else live_heldout()
    built = build_manifest(load_traces(args.traces), heldout)
    manifest, selected = built["manifest"], built["selected"]
    if not selected:
        raise GateError("no traces survived multi-trial filter + decontamination")
    write_atomic(out / MANIFEST_NAME, json.dumps(manifest, indent=2, sort_keys=True).encode())
    spec = sdpo.build_lora_spec(layers)
    sdpo.validate_lora_spec(spec)
    steps = SMOKE_STEPS if args.smoke else args.steps
    if not args.dry_run and (steps <= 0 or (args.stop_after is not None and args.stop_after < 0)):
        raise GateError("live training requires positive steps and a nonnegative stop-after")
    cfg = train_config(args.model, steps, args.seed, manifest["manifest_sha256"],
                       lr=0.15 if args.dry_run else 2e-4)
    drive = Path(args.drive_dir) if args.drive_dir else None
    log_path = out / "train_log.jsonl"
    eval_n = SMOKE_EVAL if args.smoke else len(heldout)
    if args.dry_run:
        tb = sdpo.token_budget_report([{"prompt_ids": t["prompt"].split(), "response_ids": t["response"].split()}
                                      for t in selected], args.token_budget)
        if not tb["within_budget"]:
            raise GateError("assistant-token budget exceeded")
        with open(log_path, "a") as lf:
            state = run_training(cfg, drive, stop_after=args.stop_after, cu_rate=args.cu_rate,
                                 log=lambda r: lf.write(json.dumps(r) + "\n"))
        if not state["complete"]:
            return {"complete": False, "step": state["step"]}
        first, last = state["log"][0]["loss"], state["log"][-1]["loss"]
        progress = max(0.0, min(1.0, 1 - last / first)) if first > 0 else 0.0
        ev = paired_eval(heldout, selected, progress, limit=eval_n)
        base_g, stk_g = retention_report()
        ret = full_retention(ev, {s: base_g[s]["guards"] for s in base_g},
                             {s: stk_g[s]["guards"] for s in stk_g})
        tensors = lora_tensors(state["params"], layers)
    else:
        state, model, tok, tb = train_real(cfg, selected, log_path, drive_dir=drive,
                                           stop_after=args.stop_after, cu_rate=args.cu_rate,
                                           token_budget=args.token_budget)
        if not state["complete"]:
            return {"complete": False, "step": state["step"]}
        first, last = state["log"][0]["loss"], state["log"][-1]["loss"]
        tasks = heldout[:eval_n]
        ev, base_guards, distilled_guards = evaluate_real(model, tok, tasks)
        ret = sdpo.evaluate_stage_retention(
            {s["seed"]: {"target": s["base_success"], "guards": base_guards[s["seed"]]} for s in ev["per_seed"]},
            {s["seed"]: {"target": s["distilled_success"], "guards": distilled_guards[s["seed"]]}
             for s in ev["per_seed"]},
        )
        kld = full_vocab_kld(model, tok, tasks)
        tensors = real_lora_tensors(model)
    drift = max(0.0, max(-v["delta_rate"] for v in ret["guards"].values()))
    all_len = [len(t["response"]) for t in built_all_hard(args.traces)]
    sel_len = [len(t["response"]) for t in selected if t.get("category") == "multi_step_workflow"]
    len_ratio = (sum(sel_len) / len(sel_len)) / (sum(all_len) / len(all_len)) if sel_len and all_len else 0.0
    gate_ev = {"teacher_context": "external", "hard_tier": {"len_ratio": len_ratio, "acc_delta": ev["hard_tier_acc_delta"]},
               "guard_drift": drift,
               "seeds": [{"seed": s["seed"], "heldout": True, "len_ratio": len_ratio,
                          "acc_delta": s["distilled_success"] - s["base_success"], "guard_drift": drift}
                         for s in ev["per_seed"]]}
    gates = eval_opsd_gates(gate_ev)
    gguf = out / GGUF_NAME
    sha = write_gguf_lora(gguf, tensors)
    gg = verify_gguf(gguf, sha, layers)
    smoke = smoke_gate(state, ev["n_tasks"]) if args.smoke else None
    receipt = {"task": TASK, "model": args.model, "dry_run": bool(args.dry_run), "smoke": smoke, "budget_g4h": budget,
               "lora": {k: spec[k] for k in ("r", "lora_alpha", "target_modules", "num_layers")},
               "token_budget": tb, "manifest_sha256": manifest["manifest_sha256"],
               "rejected_flaky_single_pass": manifest["rejected_flaky_single_pass"],
               "decontam_drop_counts": manifest["decontam"]["drop_counts"], "opsd_gates": gates,
               "opsd_go": all(v == "PASS" for v in gates.values()),
               "training": {"steps": state["step"], "resumed_from": state["resumed_from"], "final_loss": last,
                            "first_loss": first, "cu": state["cu"], "cu_rate": args.cu_rate,
                            "step_log": str(log_path.name)},
               "eval": ev, "retention": ret, "gguf": gg,
               "decision": "CANDIDATE_ONLY" if ev["delta_success"] > 0 and ret["stacked_decision"] == "PROMOTE_STACK"
               else "HOLD_KEEP_BASE", "production_routing_modified": False}
    if not args.dry_run:
        receipt["training"]["step_metrics"] = state["log"]
        receipt["full_vocab_kld"] = kld
    write_atomic(out / RECEIPT_NAME, json.dumps(receipt, indent=2, sort_keys=True).encode())
    sums = "".join(f"{sha256_file(out / n)}  {n}\n" for n in (GGUF_NAME, MANIFEST_NAME, RECEIPT_NAME))
    write_atomic(out / SUMS_NAME, sums.encode())
    if args.out_tar:
        with tarfile.open(args.out_tar, "w") as tf:
            for n in (GGUF_NAME, MANIFEST_NAME, RECEIPT_NAME, SUMS_NAME):
                ti = tf.gettarinfo(str(out / n), arcname=n)
                ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
                with open(out / n, "rb") as f:
                    tf.addfile(ti, f)
    receipt["complete"] = True
    return receipt


def built_all_hard(traces_path: str | None) -> list[dict]:
    return [t for t in load_traces(traces_path) if t.get("category") == "multi_step_workflow"
            and classify_trace(t["trials"]) != "stable_fail"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--traces", default=None, help="optional JSONL: id,prompt,response,trials[,category,source]")
    ap.add_argument("--out-dir", default="rsigalaxy_out")
    ap.add_argument("--out-tar", default=None)
    ap.add_argument("--drive-dir", default=None, help="checkpoint/resume dir (Drive)")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps / {SMOKE_EVAL} held-out tasks gate")
    ap.add_argument("--dry-run", action="store_true", help="deterministic CPU, zero network/GPU")
    ap.add_argument("--steps", type=int, default=FULL_STEPS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-g4h", type=float, default=3.5)
    ap.add_argument("--cu-rate", type=float, default=CU_PER_G4H)
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None, help="stop after N steps (preemption drill)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    r = run(parse_args(argv))
    print(json.dumps({k: r.get(k) for k in ("complete", "step", "decision", "manifest_sha256",
                                              "rejected_flaky_single_pass", "opsd_go")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
