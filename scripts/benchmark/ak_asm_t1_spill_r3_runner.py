#!/usr/bin/env python3
"""AK-ASM-T1-SPILL-R3: isolated per-kernel MI210 correctness runner for the 53 R9 scratch-spill retargeted .co objects.

Inputs (read-only):
  fail_list2.txt                    the 53 scratch-spill .co (relative to hsa/gfx90a/)
  harness r3-20261122 workdir       op_runner.py / job.judge / INSTALL_MANIFEST.json (sha256 of every installed .co)
  r3-20261122 + spill-iso results   already-verified verdicts, merged first (never re-run)

Per-kernel rule (pre-registered; diagnostic, futility-only; a KEEP is a port-candidate flag, not a promotion):
  each remaining kernel with a harness case runs that case in its OWN fresh container (one subprocess, hard timeout,
  AMD_SERIALIZE_KERNEL=3 + HIP_LAUNCH_BLOCKING=1 so a fault is raised at the faulting launch). Verdict for THAT kernel only:
    KEEP              its LoadKernel appears, >= 1 family check, all pass
    CORRECTNESS-FAIL  its LoadKernel appears and a family check fails, OR an HSA/memory fault whose last preceding gfx90a
                      LoadKernel is this kernel
    DROP              its LoadKernel appears and the run hung / timed out / crashed without attributing the fault to another
                      kernel (hang recorded and skipped, no retry)
    NO-HARNESS-CASE   no op_test maps to the kernel, or the mapped case ran cleanly but the heuristic never loaded it
    INCONCLUSIVE      infra error / fault attributed to a different kernel (reported, not retried)
  After any crash/hang/timeout: GPU health probe (no leftover container, rocm-smi rc 0, no foreign KFD residue). A failed probe
  or a second hang stops the packet (rc 3). rocm-smi receipts before/after every kernel. Resumable per kernel (--resume).

CLI: python3 scripts/benchmark/ak_asm_t1_spill_r3_runner.py [--dry-run] [--only REGEX] [--no-lock]
Re-execs under: region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- taskset -c 16-23 nice -n 19 ... --inner
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data/c26-campaign-20261130/AK-ASM-T1-SPILL-R3.json"
LOGDIR = Path("/mnt/raid0/llm/tmp/ak-asm-t1-spill-r3/units")
T1 = Path("/mnt/raid0/llm/tmp/ak-asm-t1-20261105")
SPILL_LIST = T1 / "fail_list2.txt"
SRC = T1 / "aiter-src-90a-r3"
HSA = SRC / "hsa/gfx90a"
PYDEPS = "/mnt/raid0/llm/tmp/rock-aiter-gfx90a-20261105/rock-aiter-prebuild-20261105/pydeps"
HARNESS = Path("/mnt/raid0/llm/tmp/ak-asm-t1-harness-r3-20261122")  # r3 code that produced the merged verdicts
MANIFEST = HARNESS / "INSTALL_MANIFEST.json"
PRIOR = {"ak-asm-t1-harness-r3-20261122": HARNESS / "out/results.jsonl",
         "ak-asm-t1-spill-iso-gpu-20261122": Path("/mnt/raid0/llm/tmp/ak-asm-t1-spill-iso-gpu-20261122/out/results.jsonl")}
IMG = "vllm/vllm-openai-rocm@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba"
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
SLOT = "mi210-run"
HOST_CPUS = "16-23"
CPUSET = "16-23"
TIMEOUT_S = 1200          # per kernel hard wall (pilot walls: fmoe 20-250 s, JIT first use ~200 s)
IDLE_S = 300              # op_runner watchdog: no output after a gfx90a load
SER = {"AMD_SERIALIZE_KERNEL": "3", "HIP_LAUNCH_BLOCKING": "1"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LOAD_RE = re.compile(r"LoadKernel: (\S+) hsaco: (\S+)")
FAULT_RE = re.compile(r"HSA_STATUS_ERROR_(?:MEMORY_FAULT|EXCEPTION|INVALID_ISA)|Memory access fault|GPU (?:page )?fault|"
                      r"illegal memory access|hipErrorIllegalAddress", re.I)


def G(flags, *values, tup=None):
    return {"flags": flags if isinstance(flags, list) else [flags], "values": list(values), "tuple": tup}


def now():
    return time.strftime("%FT%TZ", time.gmtime())


def sha(p: Path):
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


# ---------------------------------------------------------------- kernel -> harness case
def case_for(rel: str):
    """Map a spill .co to an AITER op_test case (dict) or None. Pure name mapping, decided before any run."""
    name = rel.rsplit("/", 1)[-1]
    act = "gelu" if "/gelu/" in rel or name.endswith("_gelu.co") else "silu"
    def moe(test, idim=1024):
        return {"script": "op_tests/test_moe.py", "family": "fmoe",
                "groups": [G(["-t", "--test"], test), G(["-d", "--dtype"], "bf16"), G(["-m", "--token"], 32, 128),
                           G(["-hd", "--hidden_dim"], 4096), G(["-id", "--inter_dim"], idim), G(["-e", "--expert"], 32),
                           G(["-k", "--topk"], 5), G(["-a", "--activation"], act)]}
    if name == "fmoe_b16.co" or "noquantBf16_g1u0" in name:
        return moe("test_fmoe_16_bit")
    if "g1u0" in name and ("int8" in name.lower()):
        return moe("g1u0_int8smoothquant")
    if "g1u1" in name and ("_smf" in name or name.startswith("fmoe_int8_g1u1")):
        return moe("g1u1_int8smoothquant")
    if "pertokenInt8_g1u1" in name:
        return moe("g1u1_int8quant")
    if rel.startswith("mla/mla_dec_stage1_bf16_a16w16_subQ128_mqa128"):
        return {"script": "op_tests/test_mla.py", "family": "mla",
                "groups": [G(["-d", "--dtype"], "bf16"), G(["-kvd", "--kv_dtype"], "bf16"), G(["-n", "--nhead"], "128,1", tup="comma"),
                           G("-b", 1), G("-c", 1024)]}
    return None


# ---------------------------------------------------------------- prior verdict merge
def last_load_before_fault(log_text: str):
    t = ANSI.sub("", log_text)
    m = FAULT_RE.search(t)
    if not m:
        return None
    loads = [p for _, p in LOAD_RE.findall(t[: m.start()]) if "/gfx90a/" in p]
    return loads[-1] if loads else None


def spill_of(path: str, spill: set[str]):
    rel = path.split("/gfx90a/", 1)[-1].lstrip("/")
    return rel if rel in spill else None


def merge_prior(spill: set[str]):
    got: dict[str, dict] = {}
    for row, p in PRIOR.items():
        try:
            lines = p.read_text().splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                u = json.loads(ln)
            except ValueError:
                continue
            if u.get("mode") != "full" or not u.get("final"):
                continue
            loads = [x.split(" <- ", 1)[-1] for x in u.get("gfx90a_loads") or []]
            ev = {"row": row, "unit": u.get("unit_id"), "status": u.get("status"), "reason": (u.get("reason") or "")[:300],
                  "max_abs_err": u.get("max_abs_err"), "log": u.get("log")}
            if u.get("status") == "pass":
                for path in loads:
                    k = spill_of(path, spill)
                    if k and got.get(k, {}).get("verdict") != "CORRECTNESS-FAIL":
                        got[k] = {"verdict": "KEEP", "source": "prior", "evidence": ev}
            else:
                txt = ""
                if u.get("log"):
                    try:
                        txt = Path(u["log"]).read_text(errors="replace")
                    except OSError:
                        txt = ""
                culprit = last_load_before_fault(txt) or (re.search(r"after gfx90a LoadKernel (\S+\.co)", u.get("reason") or "") or [None, None])[1]
                if culprit:
                    k = spill_of(culprit, spill) or next((s for s in spill if s.endswith("/" + culprit) or s == culprit), None)
                    if k:
                        got[k] = {"verdict": "CORRECTNESS-FAIL", "source": "prior", "evidence": {**ev, "faulting_kernel": culprit}}
    return got


# ---------------------------------------------------------------- GPU receipts / health
def sh(argv, timeout=60):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", repr(e)


def rocm_smi():
    rc, out, err = sh(["rocm-smi", "--showuse", "--showmemuse", "--showtemp", "--showpower", "--showclocks", "--showpids", "--json"])
    try:
        data = json.loads(out)
    except ValueError:
        data = {"raw": out[-2000:]}
    return {"at": now(), "rc": rc, "data": data, "stderr": err[-400:]}


def health_probe(cname: str):
    rc_ps, ps, _ = sh(["docker", "ps", "-q", "--filter", f"name={cname}"])
    if ps.strip():
        sh(["docker", "kill", cname])
        time.sleep(5)
        rc_ps, ps, _ = sh(["docker", "ps", "-q", "--filter", f"name={cname}"])
    smi = rocm_smi()
    pids = json.dumps(smi["data"]).lower()
    ok = rc_ps == 0 and not ps.strip() and smi["rc"] == 0 and '"pid' not in pids
    return {"ok": ok, "leftover_container": bool(ps.strip()), "rocm_smi": smi}


# ---------------------------------------------------------------- one kernel, one container
def run_kernel(rel: str, case: dict, judge_fn):
    tag = re.sub("[^a-z0-9]", "-", rel.lower())[-40:]
    cname = f"ak-asm-spill-r3-{tag}-{os.getpid()}"
    log = LOGDIR / f"{tag}-{int(time.time())}.log"
    spec = {"run": rel, "op": case["family"], "script": case["script"], "groups": case["groups"], "timeout": TIMEOUT_S - 120,
            "patch": None, "idle_s": IDLE_S}
    inner = f"cd /aiter && pip uninstall -y amd-aiter aiter >/dev/null 2>&1 || true; python3 /pk/op_runner.py '{json.dumps(spec)}'"
    env = {"GPU_ARCHS": "gfx90a", "PYTORCH_ROCM_ARCH": "gfx90a", "MAX_JOBS": "8", "AITER_JIT_DIR": "/aiter/aiter/jit",
           "PYTHONPATH": "/aiter:/pydeps", "HIP_VISIBLE_DEVICES": "0", "AITER_LOG_LEVEL": "INFO", **SER}
    argv = ["docker", "run", "--rm", "--name", cname, "--entrypoint", "/bin/bash", "--device", "/dev/kfd", "--device", "/dev/dri",
            "--group-add", "video", "--ipc", "host", "--security-opt", "seccomp=unconfined", "--cpuset-cpus", CPUSET,
            "--ulimit", "core=0"]
    for k, v in env.items():
        argv += ["-e", f"{k}={v}"]
    argv += ["-v", f"{SRC}:/aiter", "-v", f"{PYDEPS}:/pydeps", "-v", f"{HARNESS}:/pk:ro", IMG, "-c", inner]
    pre = rocm_smi()
    t0 = time.time()
    timed_out = False
    with open(log, "w") as fh:
        p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            sh(["docker", "kill", cname])
            try:
                rc = p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = p.wait()
    wall = round(time.time() - t0, 1)
    txt = log.read_text(errors="replace")
    runner = None
    for ln in txt.splitlines():
        if ln.startswith("RUNNER_RESULT "):
            try:
                runner = json.loads(ln[len("RUNNER_RESULT "):])
            except ValueError:
                pass
    target_re = re.escape("/gfx90a/" + rel)
    unit = {"unit": rel, "family": case["family"], "load_re": target_re, "msg_re": None, "timeout": TIMEOUT_S, "tol": None,
            "idle_s": IDLE_S}
    status, reason, info = judge_fn(unit, txt, runner, rc, "op_timeout" if timed_out else None)
    clean = ANSI.sub("", txt)
    loaded = bool(re.search(target_re, clean))
    fault = FAULT_RE.search(clean)
    culprit = last_load_before_fault(txt)
    if fault and culprit:
        verdict = "CORRECTNESS-FAIL" if culprit.endswith("/gfx90a/" + rel) else "INCONCLUSIVE"
        reason = f"fault after LoadKernel {culprit}: {reason}"
    elif not loaded:
        verdict = "NO-HARNESS-CASE" if status in ("vacuous", "pass", "fail") and not timed_out else "INCONCLUSIVE"
        reason = f"case ran (status {status}) but {rel} never loaded" + ("" if verdict == "NO-HARNESS-CASE" else f": {reason}")
    elif status == "pass":
        verdict = "KEEP"
    elif status == "fail":
        verdict = "CORRECTNESS-FAIL"
    elif status in ("hang", "crash") or timed_out:
        verdict = "DROP"
    else:
        verdict = "INCONCLUSIVE"
    probe = health_probe(cname) if (status in ("hang", "crash") or timed_out or fault or (rc or 0) < 0) else None
    return {"verdict": verdict, "source": "this-run", "status": status, "reason": reason[:400], "rc": rc, "timed_out": timed_out,
            "hang": status == "hang", "wall_s": wall, "loaded": loaded, "faulting_kernel": culprit if fault else None,
            "max_abs_err": info.get("max_abs_err"), "n_family_checks": info.get("n_family_checks"),
            "gfx90a_loads": info.get("gfx90a_loads"), "other_loads": info.get("other_loads"), "infra_lines": info.get("infra_lines"),
            "case": {"script": case["script"], "groups": case["groups"], "env": SER}, "log": str(log),
            "rocm_smi_pre": pre, "rocm_smi_post": rocm_smi(), "health_probe": probe, "at": now()}


# ---------------------------------------------------------------- doc
def build_doc(spill, prior, results, meta):
    kern = {}
    for rel in spill:
        if rel in results:
            kern[rel] = results[rel]
        elif rel in prior:
            kern[rel] = prior[rel]
        elif case_for(rel) is None:
            kern[rel] = {"verdict": "NO-HARNESS-CASE", "source": "static", "reason": "no AITER op_test maps to this kernel"}
        else:
            kern[rel] = {"verdict": "PENDING", "source": None}
    counts: dict[str, int] = {}
    for v in kern.values():
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    tested = [v for v in kern.values() if v["verdict"] in ("KEEP", "CORRECTNESS-FAIL", "DROP")]
    bad = [v for v in tested if v["verdict"] != "KEEP"]
    futility = bool(tested) and len(bad) * 2 > len(tested)
    complete = counts.get("PENDING", 0) == 0
    return {"id": "AK-ASM-T1-SPILL-R3", "handoff_task": "autokernel-loop.md:AK-ASM-T1-SPILL-R3", "gpu": "MI210 gfx90a",
            "image": IMG, "aiter_src": str(SRC), "harness": str(HARNESS), "spill_list": str(SPILL_LIST),
            "spill_list_sha256": sha(SPILL_LIST), "n_spill": len(spill), "counts": counts, "complete": complete,
            "futility_flag": futility, "stopped": meta.get("stopped"), "verdict": (
                "PENDING" if not complete else "FUTILITY_SYSTEMATIC" if futility else "ANSWERED"),
            "gate_class": "diagnostic, futility-only", "kernels": kern, "meta": meta, "updated_at": now()}


def write(doc):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n")
    tmp.replace(OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print plan (counts, prior verdicts, cases); no GPU, no write")
    ap.add_argument("--only", default=None, help="regex over spill rel paths to restrict this pass")
    ap.add_argument("--no-lock", action="store_true", help="skip region-lock re-exec (debug only)")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    spill = [ln.strip() for ln in SPILL_LIST.read_text().splitlines() if ln.strip()]
    sset = set(spill)
    prior = merge_prior(sset)
    old = {}
    if OUT.exists():
        try:
            old = {k: v for k, v in json.loads(OUT.read_text()).get("kernels", {}).items() if v.get("source") == "this-run"}
        except ValueError:
            old = {}
    todo = [r for r in spill if r not in prior and r not in old and case_for(r) is not None
            and (a.only is None or re.search(a.only, r))]
    nocase = [r for r in spill if case_for(r) is None and r not in prior]
    plan = {"n_spill": len(spill), "already_verdicted_prior": {k: v["verdict"] for k, v in prior.items()},
            "already_verdicted_this_runner": len(old), "no_harness_case_static": nocase, "remaining_to_run": len(todo),
            "todo": todo}
    if len(spill) != 53:
        print(f"refusing: expected 53 spill kernels, got {len(spill)}", file=sys.stderr)
        return 2
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0

    man = json.loads(MANIFEST.read_text())["co"]
    bad = [r for r in spill if r not in man or sha(HSA / r) != man[r]["sha256"]]
    if bad:
        print(f"install-missing: {len(bad)} spill .co missing/changed vs {MANIFEST}: {bad[:3]}", file=sys.stderr)
        return 5

    if not (a.inner or a.no_lock):
        cmd = [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive", "--tag", "AK-ASM-T1-SPILL-R3", "--",
               "nice", "-n", "19", "taskset", "-c", HOST_CPUS, sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--inner"]
        return subprocess.call(cmd, env={**os.environ, "HIP_VISIBLE_DEVICES": "0"})

    os.environ["HIP_VISIBLE_DEVICES"] = "0"
    sys.path.insert(0, str(HARNESS))
    import job as r3job  # noqa: E402  (r3 judge: same rules that produced the merged prior verdicts)

    LOGDIR.mkdir(parents=True, exist_ok=True)
    results = dict(old)
    meta = {"started_at": now(), "region_lock": {"slot": SLOT, "gpu_quiet": "exclusive"}, "host_cpus": HOST_CPUS,
            "manifest_sha256": sha(MANIFEST), "prior_rows": {k: str(v) for k, v in PRIOR.items()},
            "rocm_smi_start": rocm_smi(), "stopped": None}
    write(build_doc(spill, prior, results, meta))
    hangs = 0
    for i, rel in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {rel}", flush=True)
        r = run_kernel(rel, case_for(rel), r3job.judge)
        results[rel] = r
        print(f"   -> {r['verdict']} ({r['status']}, {r['wall_s']} s) {r['reason'][:160]}", flush=True)
        hangs += int(r["hang"] or r["timed_out"])
        stop = None
        if r["health_probe"] is not None and not r["health_probe"]["ok"]:
            stop = f"GPU health probe failed after {rel}"
        elif hangs >= 2:
            stop = f"second hang/timeout at {rel}"
        if stop:
            meta["stopped"] = {"at": now(), "reason": stop, "rc": 3}
            write(build_doc(spill, prior, results, meta))
            print(f"STOP: {stop}", flush=True)
            return 3
        write(build_doc(spill, prior, results, meta))
    meta["finished_at"] = now()
    meta["rocm_smi_end"] = rocm_smi()
    doc = build_doc(spill, prior, results, meta)
    write(doc)
    print(json.dumps({"counts": doc["counts"], "verdict": doc["verdict"], "out": str(OUT)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
