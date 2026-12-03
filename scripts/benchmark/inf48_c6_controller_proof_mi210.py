#!/usr/bin/env python3
"""INF48-C6-CONTROLLER-PROOF (MI210): ONE supervised discovery-controller iteration with C6 admission.

Handoff: rocm-kernel-authoring.md INF48-C6-CONTROLLER-PROOF. r13 died on an untyped
"C6 oracle stdout must not be empty" (fixed 5d16a37ad); r15 died on the same defect one
level down, "C6 leg 1 stdout must not be empty": the sealed-receipt REOPEN was stricter
than the SEAL for candidate-leg stdout. Fixed by one shared seal/reopen stdio policy
(gpu_source_evidence._C6_SPLIT_STDIO_ALLOW_EMPTY); this runner refuses to launch without it.

S1 safety: the whole job runs under
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive   (numactl --physcpubind=0-15 --membind=0)
and is FAIL-CLOSED on any non-Node-0 CPU affinity:
  * static audit of the code pin + sealed bundle (runtime.json cpu_list, the factory's
    hard-coded rocprofv3 `taskset -c`, the static registry build cpu list);
  * runtime audit: every process in the supervisor's cgroup / session is sampled for
    Cpus_allowed_list; any CPU outside 0-15 stops the supervisor -> FUTILITY_AFFINITY.

Steps (live): preflight -> validate-only -> rocm-smi pre -> discovery_supervisor start ->
poll (first admission record / controller complete / waiting_resource / dead / deadline /
affinity violation) -> stop -> collect sealed C6 receipts (c6-receipt.json PASS,
c6-refusal.json typed refusal) + controller disposition -> rocm-smi post -> OUTPUT JSON.
Any untyped error -> FUTILITY_*, no retries.

Usage:
  inf48_c6_controller_proof_mi210.py --dry-run [--init-bundle]   # no GPU: checks + affinity audit + validate-only
  inf48_c6_controller_proof_mi210.py [--init-bundle]             # re-execs itself under region-lock
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
LOCK_ARGV = [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive",
             "--tag", "INF48-C6-CONTROLLER-PROOF"]
SLOT_CPUS = frozenset(range(0, 16))          # Node 0 physical cores only
SLOT_LINE = re.compile(r"^mi210-run\s+cpus=0-15\s+gpu=exclusive\s+.*pin=numactl --physcpubind=0-15 --membind=0\s*$")
TMP = Path("/mnt/raid0/llm/tmp/inf48-c6-controller-proof-mi210")
OUTPUT = REPO / "data/c26-campaign-20261130/INF48-C6-CONTROLLER-PROOF-MI210.json"
CTRL = "scripts/kernel_rnd/autokernel/controller"
SUP_MODULE = "scripts.kernel_rnd.autokernel.controller.discovery_supervisor"
FACTORY_MODULE = "autokernel.controller.discovery_deployment_factory"
# Node-0 affinity overrides (S1 runs 0-15, builds 16-23; S2 owns Nodes 1-3).
AFFINITY_ENV = {"AK_GPU_PROFILE_CPUS": "0-15", "AK_GPU_RUNTIME_CPUS": "0-15", "AK_SOURCE_BUILD_CPUS": "16-23"}
BUILD_CPUS = frozenset(range(16, 24))
BUNDLE = Path("/mnt/raid0/llm/tmp/c6-live-proof-validate-20261203-s1-r2")
ENV = {"HIP_VISIBLE_DEVICES": "0", "HSA_OVERRIDE_CPU_AFFINITY_DEBUG": "0", **AFFINITY_ENV}
LOCK_ENV = "INF48_C6_LOCKED"
TYPED_EXTRA = ("ActorDeadline", "PORTFOLIO_EXHAUSTED_NO_ADMISSION",
               "CONTROLLER_COMPLETE_NO_ADMISSION", "C6_SEALED_REFUSALS_NO_ADMISSION")


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_set(spec: str) -> set[int]:
    out: set[int] = set()
    for part in filter(None, spec.replace(" ", "").split(",")):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def sh(argv: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, **kw)


def code_env(code: Path, **extra: str) -> dict[str, str]:
    return dict(os.environ, **ENV, PYTHONPATH=f"{code}:{code}/scripts/kernel_rnd",
                PYTHONDONTWRITEBYTECODE="1", **extra)


# ---- preflight ----------------------------------------------------------------------------------------------------
def git_identity(code: Path) -> dict:
    head = sh(["git", "-C", str(code), "rev-parse", "HEAD"]).stdout.strip()
    dirty = sh(["git", "-C", str(code), "status", "--porcelain", "--", CTRL]).stdout.splitlines()
    gse = code / CTRL / "gpu_source_evidence.py"
    return {"code": str(code), "head": head, "controller_dirty_paths": dirty,
            "gpu_source_evidence_sha256": sha256(gse) if gse.is_file() else None}


def stdio_fix_present(code: Path) -> bool:
    """Leg + oracle stdout reopen must share the seal policy (r13/r15 root cause)."""
    src = (code / CTRL / "gpu_source_evidence.py").read_text()
    return ('_C6_SPLIT_STDIO_ALLOW_EMPTY: Mapping[str, bool] = {"stdout": True, "stderr": True}' in src
            and '(("stdout", False), ("stderr", True))' not in src)


def _effective(src: str, const: str, default_pat: str) -> list[str]:
    """CPU lists a site resolves to: env override (from ENV) if wired, else the literal."""
    m = re.search(rf'{const}\s*=\s*os\.environ\.get\("(\w+)",\s*"([0-9,\-]+)"\)', src)
    if m:
        return [ENV.get(m.group(1), m.group(2))]
    return [x.group(1) for x in re.finditer(default_pat, src)]


def affinity_audit(code: Path, bundle: Path) -> list[str]:
    """Every CPU list the sealed controller can pin to must lie inside Node 0 (run 0-15, build 16-23)."""
    bad: list[str] = []
    fac = (code / CTRL / "discovery_deployment_factory.py").read_text()
    reg = (code / CTRL / "discovery_static_registry.py").read_text()
    for cl in _effective(fac, "_PROFILE_CPU_LIST", r'"/usr/bin/taskset",\s*"-c",\s*"([0-9,\-]+)"'):
        if not cpu_set(cl) <= SLOT_CPUS:
            bad.append(f"factory rocprofv3 profile argv pins taskset -c {cl}")
    for cl in _effective(fac, "_RUNTIME_CPU_LIST", r'"cpu_list":\s*"([0-9,\-]+)"'):
        if not cpu_set(cl) <= SLOT_CPUS:
            bad.append(f"factory bundle runtime.json template cpu_list {cl}")
    for cl in _effective(reg, "_BUILD_CPU_LIST", r'^_BUILD_CPU_LIST\s*=\s*"([0-9,\-]+)"'):
        if not cpu_set(cl) <= BUILD_CPUS:
            bad.append(f"static registry source-build cpu list {cl}")
    rt = bundle / "config/runtime.json"
    if rt.is_file():
        cl = json.loads(rt.read_text()).get("cpu_list", "")
        if not cpu_set(str(cl)) <= SLOT_CPUS:
            bad.append(f"sealed bundle runtime.json cpu_list {cl}")
    return bad


def slot_check() -> dict:
    r = sh([LOCK, "slots"], timeout=60) if Path(LOCK).is_file() else None
    line = next((ln for ln in (r.stdout.splitlines() if r else []) if ln.startswith("mi210-run")), "")
    return {"line": line.strip(), "ok": bool(SLOT_LINE.match(line.strip()))}


def mi210_numa() -> dict:
    for dev in Path("/sys/class/drm").glob("card*/device"):
        try:
            if (dev / "device").read_text().strip() == "0x740f":
                return {"pci": dev.resolve().name, "numa_node": int((dev / "numa_node").read_text())}
        except OSError:
            continue
    return {"pci": None, "numa_node": None}


def validate_only(code: Path, deploy: Path) -> dict:
    r = sh([sys.executable, "-s", "-B", "-m", FACTORY_MODULE, "--deployment", str(deploy), "--validate-only"],
           env=code_env(code), cwd=str(code / "scripts/kernel_rnd"), timeout=900)
    body = {}
    try:
        body = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    except ValueError:
        pass
    return {"rc": r.returncode, "ok": r.returncode == 0 and body.get("status") == "validated"
            and body.get("inference_executed") is False,
            "graph_sha256": body.get("graph_sha256"), "stderr_tail": r.stderr[-1200:]}


def init_bundle(code: Path, bundle: Path) -> dict:
    r = sh([sys.executable, "-s", "-B", "-m", FACTORY_MODULE, "--initialize-bundle", str(bundle), "--c6-admission"],
           env=code_env(code), cwd=str(code / "scripts/kernel_rnd"), timeout=900)
    return {"rc": r.returncode, "stdout": r.stdout[-600:], "stderr_tail": r.stderr[-1200:]}


# ---- receipts -----------------------------------------------------------------------------------------------------
def rocm_smi() -> dict:
    out = {}
    for a in (["--showclocks"], ["--showpower"], ["--showtemp"], ["--showmeminfo", "vram"], ["--showuse"],
              ["--showpids"]):
        try:
            p = sh(["rocm-smi", *a, "--json"], timeout=30)
            out[a[0]] = json.loads(p.stdout) if p.stdout.strip().startswith("{") else p.stdout[-500:]
        except Exception as e:  # noqa: BLE001 - receipt only
            out[a[0]] = f"error: {e!r}"
    return out


def c6_receipts(roots: list[Path]) -> dict:
    found: dict[str, list] = {"pass_receipts": [], "sealed_refusals": []}
    for root in roots:
        if not root.is_dir():
            continue
        for name, key in (("c6-receipt.json", "pass_receipts"), ("c6-refusal.json", "sealed_refusals")):
            for p in sorted(root.rglob(name)):
                try:
                    body = json.loads(p.read_text())
                except (OSError, ValueError):
                    body = {}
                found[key].append({"path": str(p), "sha256": sha256(p),
                                   "per_leg": len(body.get("per_leg_bindings") or []),
                                   "verdict": body.get("verdict") or body.get("status"),
                                   "refusal": body.get("refusal") or body.get("failed_legs")})
    return found


def process_affinity_violations(roots: list[Path]) -> list[dict]:
    """Cpus_allowed_list of every pid in the supervisor's identity + cgroup trees."""
    pids: set[int] = set()
    for root in roots:
        for ident in root.glob("identity.json"):
            try:
                d = json.loads(ident.read_text())
            except (OSError, ValueError):
                continue
            for role in ("supervisor", "child"):
                pid = (d.get(role) or {}).get("pid")
                if isinstance(pid, int):
                    pids.add(pid)
            cg = d.get("cgroup") or (d.get("supervisor") or {}).get("cgroup")
            if isinstance(cg, str) and Path(cg).is_dir():
                for procs in Path(cg).rglob("cgroup.procs"):
                    try:
                        pids.update(int(x) for x in procs.read_text().split())
                    except (OSError, ValueError):
                        pass
    bad = []
    for pid in sorted(pids):
        try:
            st = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            continue
        m = re.search(r"^Cpus_allowed_list:\s*(\S+)", st, re.M)
        if m and not cpu_set(m.group(1)) <= SLOT_CPUS:
            bad.append({"pid": pid, "cpus_allowed": m.group(1)})
    return bad


# ---- live iteration -----------------------------------------------------------------------------------------------
def iterate(code: Path, deploy: Path, out: Path, deadline: float) -> dict:
    sys.path[:0] = [str(code), str(code / "scripts/kernel_rnd")]
    from autokernel.controller import discovery_deployment as dd  # noqa: PLC0415 - code pin import

    nest = out / "nested-claim-root"
    nest.mkdir(parents=True, exist_ok=True)
    rt = out / "supervisor-runtime"
    config = dd.load_deployment_config(deploy)
    evidence = config.evidence_root / "c6-admission.jsonl"
    before = sum(1 for _ in evidence.open()) if evidence.exists() else 0
    senv = code_env(code, ORCHESTRATOR_TMP_DIR=str(nest), FILLER_ID="INF48-C6-CONTROLLER-PROOF")
    senv["PYTHONPATH"] = str(code)

    def sup(*a: str, timeout: int = 120) -> tuple[int, dict, str]:
        r = sh([sys.executable, "-B", "-m", SUP_MODULE, *a], env=senv, cwd=str(code), timeout=timeout)
        try:
            body = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        except ValueError:
            body = {"raw": r.stdout[-400:]}
        return r.returncode, body, r.stderr[-800:]

    rc, started, err = sup("start", "--deployment", str(deploy), "--runtime-root", str(rt), "--max-restarts", "0")
    if rc != 0 or started.get("status") != "live":
        return {"disposition": "SupervisorStartFailed", "typed": False, "stop_reason": "supervisor_start",
                "rc": rc, "stderr": err}
    why, lines, affinity_bad, detail = None, [], [], {}
    try:
        while True:
            time.sleep(10)
            affinity_bad = process_affinity_violations([rt])
            if affinity_bad:
                why = "affinity_violation"
                break
            lines = [json.loads(ln) for ln in evidence.open()][before:] if evidence.exists() else []
            if lines:
                why = "admission_record"
                break
            stp = config.state_root / "state.json"
            st = json.loads(stp.read_text()) if stp.exists() else {}
            pend = ((st.get("pending") or {}).get("row") or {}) if isinstance(st, dict) else {}
            if isinstance(st, dict) and st.get("complete") is True:
                why = "controller_complete"
                break
            if pend.get("status") == "waiting_resource":
                why = "pending_waiting_resource"
                detail = {"lease_detail": str((pend.get("lease") or {}).get("detail"))[:300]}
                break
            _, status, _ = sup("status", "--runtime-root", str(rt))
            if status.get("status") != "live":
                why = f"supervisor_{status.get('status')}"
                break
            if time.time() > deadline:
                why = "deadline"
                break
    finally:
        src, stopped, serr = sup("stop", "--runtime-root", str(rt), "--timeout", "60", timeout=180)
    tail = ""
    try:
        tail = (rt / "controller.stderr.log").read_text(errors="replace")[-6000:]
    except OSError:
        pass
    exc = re.findall(r"^([A-Za-z_][\w.]*(?:Error|Refusal|Exception|Deadline)): ", tail, re.M)
    cycles: dict[str, int] = {}
    try:
        for ln in (config.state_root / "journal/events.jsonl").open():
            s = json.loads(ln).get("payload", {}).get("state")
            if s:
                cycles[s] = cycles.get(s, 0) + 1
    except (OSError, ValueError):
        pass
    refusal_rows = []
    try:
        st = json.loads((config.state_root / "state.json").read_text())
        for row in st.get("iterations", []):
            if isinstance(row, dict) and "native C6 split" in str(row.get("reason", "")):
                refusal_rows.append({"reason": str(row.get("reason"))[:200],
                                     "receipt": row.get("stage_receipt_path"),
                                     "receipt_sha256": row.get("stage_receipt_sha256")})
    except (OSError, ValueError):
        pass
    if why == "affinity_violation":
        disposition = "AFFINITY_VIOLATION"
    elif why == "admission_record":
        disposition = "ADMISSION_RECORD"
    elif exc:
        disposition = exc[-1].rsplit(".", 1)[-1]
    elif why == "controller_complete":
        disposition = ("PORTFOLIO_EXHAUSTED_NO_ADMISSION" if any("portfolio_exhausted" in k for k in cycles)
                       else "CONTROLLER_COMPLETE_NO_ADMISSION")
    else:
        disposition = str(why)
    if disposition in ("PORTFOLIO_EXHAUSTED_NO_ADMISSION", "CONTROLLER_COMPLETE_NO_ADMISSION", "deadline") \
            and refusal_rows:
        disposition = "C6_SEALED_REFUSALS_NO_ADMISSION"
    typed = (disposition == "ADMISSION_RECORD" or disposition.startswith("C6") or "Refusal" in disposition
             or disposition in TYPED_EXTRA or why == "pending_waiting_resource")
    return {"disposition": disposition, "typed": typed, "stop_reason": why, "new_admission_records": len(lines),
            "admission_tail": lines[-3:], "journal_state_counts": cycles, "c6_refusal_rows": refusal_rows,
            "affinity_violations": affinity_bad, "controller_stderr_tail": tail[-2000:],
            "supervisor_start": {k: started.get(k) for k in ("launch_result", "spec_sha256")},
            "supervisor_stop": {"rc": src, "body": stopped, "stderr": serr},
            "c6_receipts": c6_receipts([config.evidence_root, config.state_root, rt]), **detail}


def verdict_of(it: dict) -> str:
    if not it.get("typed"):
        return f"FUTILITY_{'AFFINITY' if it['disposition'] == 'AFFINITY_VIOLATION' else 'CARRIER'}"
    rec = it["c6_receipts"]
    legs_ok = any(r["per_leg"] == 3 for r in rec["pass_receipts"])
    if it["disposition"] == "ADMISSION_RECORD" and legs_ok:
        return "PASS(C6_ITERATION_ADMISSION_RECORD)"
    if rec["sealed_refusals"] or it["c6_refusal_rows"]:
        return f"PASS(C6_ITERATION_TYPED_REFUSAL:{it['disposition']})"
    return f"DROP(diagnostic: C6_ITERATION_{it['disposition'].upper()})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, default=REPO, help="research code pin (default: this checkout)")
    ap.add_argument("--bundle", type=Path, default=BUNDLE)
    ap.add_argument("--init-bundle", action="store_true",
                    help="(re)seal a fresh --c6-admission bundle at --code if absent (CPU only)")
    ap.add_argument("--deadline-s", type=int, default=10800)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    code, bundle = args.code.resolve(), args.bundle
    deploy = bundle / "config/deployment.json"
    rep: dict = {"row": "INF48-C6-CONTROLLER-PROOF", "date_utc": now(), "lock": LOCK_ARGV, "env": ENV,
                 "slot_cpus": "0-15", "mi210": mi210_numa(), "git": git_identity(code)}
    if args.init_bundle and not deploy.exists():
        rep["init_bundle"] = init_bundle(code, bundle)
    checks = {"region_lock": Path(LOCK).is_file(), "slot_mi210_run_node0": slot_check(),
              "stdio_fix_present": stdio_fix_present(code), "bundle_present": deploy.is_file()}
    rep["affinity_audit"] = affinity_audit(code, bundle)
    checks["affinity_node0_only"] = not rep["affinity_audit"]
    rep["validate_only"] = validate_only(code, deploy) if deploy.is_file() else {"ok": False, "rc": None,
                                                                                  "note": "bundle absent"}
    checks["validate_only"] = rep["validate_only"]["ok"]
    rep["checks"] = checks
    ready = all(v["ok"] if isinstance(v, dict) else v for v in checks.values())
    rep["ready"] = ready
    if args.dry_run:
        print(json.dumps({**rep, "output": str(OUTPUT), "dry_run": True}, indent=2, default=str))
        return 0 if ready else 2
    if not ready:
        print(json.dumps({"refused": "preflight", **rep}, indent=2, default=str), file=sys.stderr)
        return 2
    if os.environ.get(LOCK_ENV) != "1":
        return subprocess.call([*LOCK_ARGV, "--", "env", f"{LOCK_ENV}=1", *(f"{k}={v}" for k, v in ENV.items()),
                                sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    own = os.sched_getaffinity(0)
    if not own <= SLOT_CPUS:
        print(f"refusing: own affinity {sorted(own)} escapes slot 0-15", file=sys.stderr)
        return 2
    out = TMP / f"run-{int(time.time())}"
    out.mkdir(parents=True, exist_ok=True)
    rep.update(own_affinity=sorted(own), rocm_smi_pre=rocm_smi(), run_dir=str(out))
    it = iterate(code, deploy, out, time.time() + args.deadline_s)
    rep.update(iteration=it, rocm_smi_post=rocm_smi(), verdict=verdict_of(it), finished_utc=now())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(rep, indent=2, sort_keys=True, default=str) + "\n")
    print(f"verdict: {rep['verdict']}\nwrote {OUTPUT}")
    return 0 if not rep["verdict"].startswith("FUTILITY") else 1


if __name__ == "__main__":
    sys.exit(main())
