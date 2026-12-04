#!/usr/bin/env python3
"""RT-10 re-capture: fresh 40-layer DS41-Flash prose + code routing traces, then unblock P2 and P5.

Capture tool: llama.cpp `tools/moe-trace` (`llama-moe-trace`), driven ONLY by env vars:
  MOE_TRACE_OUT (required), MOE_TRACE_DOMAIN, MOE_TRACE_MAX_SAMPLES, MOE_TRACE_SHARD_SAMPLES,
  MOE_TRACE_DECODE_TOKENS (greedy decode rows appended per window -> phase==1 rows).
llama-cli / llama-completion have no routing tap. RT-10 shape is reproduced: -b 512 (= -ub), 2 windows,
32 decode tokens -> 544 rows/sample, int16 ids [rows, 40, 6].

Pipeline (each domain on exclusive Nodes 2+3, never Node 0, never the frozen v11 store):
  HIP_VISIBLE_DEVICES=-1 numactl --cpunodebind=2,3 --interleave=1,2,3 taskset -c 48-95 llama-moe-trace ...
  -> data/ds41-verify-20261204/traces/{prose,code}/shard-*/routing_trace.{json,rows.bin,ids.i16}
  -> RT10R manifest (same schema as RT10-DS41F-TRACE-MANIFEST.json, fresh sha256s)
  -> scripts/ds41_verify_p2_census_oracle.py + scripts/ds41_verify_p5_cost_controller.py --manifest RT10R
     --trace-dir prose=... --trace-dir code=...
  -> data/ds41-verify-20261204/rt10_recapture_receipt.json

Caveat recorded in the receipt: llama-moe-trace writes spec_accepted=255 (null) for every row (no speculative tap);
P2/P5 read that byte as truthy, so their acceptance-dependent numbers are "all-accepted" upper bounds until a
DFlash/MTP verify harness labels rows.

Refuses to run while another llama-* process holds any of CPUs 48-95 (the live P6 benchmark) unless --force.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKTREE = Path("/mnt/raid0/llm/llama-worktrees/cpu-v12-ds41-verify-20261204")
DEFAULT_BINARY = Path("/mnt/raid0/llm/llama-worktrees/cpu-v12-super240-20261204/build-s240-exp/bin/llama-moe-trace")
# DS41F CSA/HCA comp masks are [n_kv, nt/n_stream, 1, n_stream]; force one unified stream like llama-server
CTX = 4096
SRC_MANIFEST = REPO / "data/c26-campaign-20261130/RT10-DS41F-TRACE-MANIFEST.json"
OUT_ROOT = REPO / "data/ds41-verify-20261204"
TRACE_ROOT = OUT_ROOT / "traces"
NEW_MANIFEST = TRACE_ROOT / "RT10R-DS41F-TRACE-MANIFEST.json"
RECEIPT = OUT_ROOT / "rt10_recapture_receipt.json"
P2_SCRIPT = REPO / "scripts/ds41_verify_p2_census_oracle.py"
P5_SCRIPT = REPO / "scripts/ds41_verify_p5_cost_controller.py"
P2_OUT = OUT_ROOT / "p2_census_oracle.json"
P5_OUT = OUT_ROOT / "p5_cost_controller_replay.json"
DOMAINS = ("prose", "code")
N_LAYERS = 40
BATCH = 512
N_SAMPLES = 2
DECODE_TOKENS = 32
CPUS = "48-95"
CPU_SET = frozenset(range(48, 96))
NUMA_PREFIX = ["numactl", "--cpunodebind=2,3", "--interleave=1,2,3", "taskset", "-c", CPUS]
FROZEN_MARKERS = ("v11", "/kernels/production/", "production-consolidated")
NULL_ACC = 255
ROW_BYTES = 16


# ---------------------------------------------------------------- helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def parse_cpulist(s: str) -> set[int]:
    out: set[int] = set()
    for part in s.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def busy_llama_pids(proc: Path = Path("/proc"), cpus=CPU_SET, self_pid: int | None = None) -> list[dict]:
    """llama-* processes whose affinity overlaps `cpus` (e.g. the live P6 benchmark on 48-95)."""
    self_pid = os.getpid() if self_pid is None else self_pid
    hits = []
    for d in proc.iterdir() if proc.is_dir() else []:
        if not d.name.isdigit() or int(d.name) == self_pid:
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
            exe = Path(argv[0].decode(errors="replace")).name if argv and argv[0] else ""
            if not exe.startswith("llama-"):
                continue
            allowed = next((ln.split(":", 1)[1] for ln in (d / "status").read_text().splitlines()
                            if ln.startswith("Cpus_allowed_list:")), "")
        except (OSError, ValueError):
            continue
        if parse_cpulist(allowed) & set(cpus):
            hits.append({"pid": int(d.name), "exe": exe, "cpus": allowed.strip()})
    return hits


def frozen_violation(path: Path) -> str | None:
    s = str(path.resolve()) if path.exists() else str(path)
    return next((m for m in FROZEN_MARKERS if m in s), None)


def default_corpus(domain: str) -> tuple[str, list[str]]:
    """Deterministic in-repo corpus: prose = sorted repo *.md, code = sorted scripts/*.py."""
    files = sorted(REPO.glob("*.md")) + sorted((REPO / "docs").rglob("*.md")) if domain == "prose" \
        else sorted((REPO / "scripts").glob("*.py"))
    text, used = [], []
    for f in files:
        try:
            text.append(f.read_text(errors="replace"))
            used.append(str(f.relative_to(REPO)))
        except OSError:
            continue
        if sum(map(len, text)) > 400_000:  # >> 2 x 512 tokens
            break
    return "\n\n".join(text), used


def model_path(src_manifest: Path) -> Path:
    return Path(json.loads(src_manifest.read_text())["model"])


def build_capture(domain: str, binary: Path, model: Path, corpus: Path, out_dir: Path, threads: int = 48) -> dict:
    env = {"HIP_VISIBLE_DEVICES": "-1",
        "LLAMA_DSV41_ZERO_CONCAT": "0", "MOE_TRACE_OUT": str(out_dir), "MOE_TRACE_DOMAIN": domain,
           "MOE_TRACE_MAX_SAMPLES": str(N_SAMPLES), "MOE_TRACE_SHARD_SAMPLES": "0",
           "MOE_TRACE_DECODE_TOKENS": str(DECODE_TOKENS), "MOE_TRACE_START_SAMPLE": "0"}
    argv = NUMA_PREFIX + [str(binary), "-m", str(model), "-f", str(corpus), "-c", str(CTX),
                          "-b", str(BATCH), "-ub", str(BATCH), "-t", str(threads), "-tb", str(threads),
                          "-ngl", "0", "--no-mmap", "-fa", "on", "-np", "1"]
    return {"domain": domain, "env": env, "argv": argv, "out_dir": str(out_dir)}


def find_shard(out_dir: Path) -> Path | None:
    shards = sorted(p.parent for p in out_dir.glob("shard-*/routing_trace.json"))
    return shards[0] if shards else None


def audit_shard(shard: Path) -> dict:
    """Shape / 40-layer / label audit of one shard; raises ValueError on contract violation."""
    m = json.loads((shard / "routing_trace.json").read_text())
    if m.get("schema") != "epyc.moe.routing_trace.v1":
        raise ValueError(f"{shard}: schema {m.get('schema')!r}")
    nl = len(m["layers"])
    if nl != N_LAYERS:
        raise ValueError(f"{shard}: {nl} layers, expected {N_LAYERS}")
    mk = max(x["top_k"] for x in m["layers"])
    rows_b = (shard / "routing_trace.rows.bin").read_bytes()
    if len(rows_b) % ROW_BYTES:
        raise ValueError(f"{shard}: rows.bin size {len(rows_b)} not a multiple of {ROW_BYTES}")
    n = len(rows_b) // ROW_BYTES
    ids_sz = (shard / "routing_trace.ids.i16").stat().st_size
    if ids_sz != n * nl * mk * 2:
        raise ValueError(f"{shard}: ids.i16 {ids_sz} B != rows {n} x {nl} x {mk} x 2")
    ids_sha = sha256_file(shard / "routing_trace.ids.i16")
    if m.get("ids", {}).get("sha256") not in (None, ids_sha):
        raise ValueError(f"{shard}: ids sha256 mismatch vs its manifest")
    phase = rows_b[14::ROW_BYTES]
    acc = rows_b[15::ROW_BYTES]
    dec = [i for i in range(n) if phase[i] == 1]
    null = sum(1 for i in dec if acc[i] == NULL_ACC)
    return {"shard": str(shard), "rows": n, "decode_rows": len(dec), "n_layers": nl, "top_k": mk,
            "ids_sha256": ids_sha, "rows_sha256": sha256_file(shard / "routing_trace.rows.bin"),
            "decode_null_acc_rows": null,
            "acc_labels": "NULL_ALL" if dec and null == len(dec) else ("PARTIAL_NULL" if null else "LABELLED"),
            "manifest": m}


def build_manifest(src: dict, audits: dict) -> dict:
    out = {k: v for k, v in src.items() if not k.endswith("_manifest")}
    out.update(task_id="RT-10R", date=time.strftime("%Y-%m-%d"), recapture_of="RT-10",
               numa_policy="HIP_VISIBLE_DEVICES=-1 " + " ".join(NUMA_PREFIX) + " (zero Node 0 impact)",
               notes="Fresh llama-moe-trace capture (cpu-v12-ds41-verify-20261204, build-cpu-exp). "
                     "spec_accepted=255 (null) on every row: no speculative tap in llama-moe-trace.")
    for dom, a in audits.items():
        ent = dict(a["manifest"])
        ent.setdefault("ids", {})
        ent["ids"] = {**ent["ids"], "sha256": a["ids_sha256"]}
        ent["rows_sha256"] = a["rows_sha256"]
        out[f"{dom}_manifest"] = ent
    return out


def analysis_cmds(manifest: Path, shards: dict, py: str = sys.executable) -> list[list[str]]:
    td = [x for dom in DOMAINS for x in ("--trace-dir", f"{dom}={shards[dom]}")]
    return [[py, str(P2_SCRIPT), "--manifest", str(manifest), "--out", str(P2_OUT), *td],
            [py, str(P5_SCRIPT), "--manifest", str(manifest), "--out", str(P5_OUT), *td]]


def run(cmd: list[str], env_extra: dict | None = None, timeout: float | None = None, log: Path | None = None) -> int:
    env = {**os.environ, **(env_extra or {})}
    if log is None:
        return subprocess.run(cmd, env=env, timeout=timeout).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        return subprocess.run(cmd, env=env, timeout=timeout, stdout=fh, stderr=subprocess.STDOUT).returncode


# ---------------------------------------------------------------- main
def plan(a) -> dict:
    model = a.model or model_path(a.src_manifest)
    caps = {}
    for dom in DOMAINS:
        corpus = getattr(a, f"{dom}_corpus") or (a.trace_root / "corpus" / f"{dom}.txt")
        caps[dom] = build_capture(dom, a.binary, model, corpus, a.trace_root / dom, a.threads)
    shards = {d: f"{a.trace_root / d}/shard-<first_window>" for d in DOMAINS}
    return {"binary": str(a.binary), "binary_exists": a.binary.exists(), "model": str(model),
            "frozen_violation": frozen_violation(a.binary), "captures": caps,
            "new_manifest": str(a.new_manifest), "analysis": analysis_cmds(a.new_manifest, shards),
            "busy_llama_on_48_95": busy_llama_pids()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan; touch nothing")
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    ap.add_argument("--model", type=Path, default=None, help="default: model from the RT-10 manifest")
    ap.add_argument("--src-manifest", type=Path, default=SRC_MANIFEST)
    ap.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    ap.add_argument("--new-manifest", type=Path, default=NEW_MANIFEST)
    ap.add_argument("--receipt", type=Path, default=RECEIPT)
    ap.add_argument("--prose-corpus", type=Path, default=None)
    ap.add_argument("--code-corpus", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per domain capture")
    ap.add_argument("--skip-capture", action="store_true", help="reuse existing shards under --trace-root")
    ap.add_argument("--force", action="store_true", help="ignore busy-CPU 48-95 guard")
    a = ap.parse_args(argv)

    p = plan(a)
    if a.dry_run:
        print(json.dumps({"dry_run": True, **p}, indent=1))
        return 0
    if p["frozen_violation"]:
        print(f"REFUSED: binary path contains frozen marker {p['frozen_violation']!r}", file=sys.stderr)
        return 2
    receipt = {"task_id": "RT-10R", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "plan": p, "domains": {}}

    if not a.skip_capture:
        if not a.binary.exists():
            print(f"BLOCKED: {a.binary} missing. Build it: cmake --build {WORKTREE}/build-cpu-exp "
                  "--target llama-moe-trace", file=sys.stderr)
            return 3
        if p["busy_llama_on_48_95"] and not a.force:
            print(f"BLOCKED: CPUs {CPUS} busy: {p['busy_llama_on_48_95']} (P6 still running?)", file=sys.stderr)
            return 4
        for dom in DOMAINS:
            cap = p["captures"][dom]
            out_dir = Path(cap["out_dir"])
            corpus = Path(cap["argv"][cap["argv"].index("-f") + 1])
            if not corpus.exists():
                text, used = default_corpus(dom)
                corpus.parent.mkdir(parents=True, exist_ok=True)
                corpus.write_text(text)
                receipt.setdefault("corpora", {})[dom] = {"path": str(corpus), "sources": used}
            receipt.setdefault("corpora", {}).setdefault(dom, {"path": str(corpus)})["sha256"] = sha256_file(corpus)
            if find_shard(out_dir) is not None:
                print(f"BLOCKED: {out_dir} already holds a shard; move it or use --skip-capture", file=sys.stderr)
                return 5
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            rc = run(cap["argv"], cap["env"], a.timeout, log=out_dir / "capture.log")
            receipt["domains"][dom] = {"capture_rc": rc, "capture_s": round(time.time() - t0, 1)}
            if rc != 0:
                receipt["status"] = f"CAPTURE_FAILED_{dom}_rc{rc}"
                _write(a.receipt, receipt)
                print(receipt["status"], file=sys.stderr)
                return 6

    audits = {}
    for dom in DOMAINS:
        shard = find_shard(a.trace_root / dom)
        if shard is None:
            receipt["status"] = f"NO_SHARD_{dom}"
            _write(a.receipt, receipt)
            print(receipt["status"], file=sys.stderr)
            return 7
        try:
            audits[dom] = audit_shard(shard)
        except ValueError as e:
            receipt["status"] = f"AUDIT_FAILED_{dom}: {e}"
            _write(a.receipt, receipt)
            print(receipt["status"], file=sys.stderr)
            return 8
        receipt["domains"].setdefault(dom, {}).update({k: v for k, v in audits[dom].items() if k != "manifest"})

    src = json.loads(a.src_manifest.read_text())
    _write(a.new_manifest, build_manifest(src, audits))
    receipt["new_manifest"] = {"path": str(a.new_manifest), "sha256": sha256_file(a.new_manifest)}
    receipt["analysis"] = {}
    for name, cmd in zip(("p2", "p5"), analysis_cmds(a.new_manifest, {d: audits[d]["shard"] for d in DOMAINS})):
        rc = run(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        st = json.loads(out.read_text()).get("status") if out.exists() else None
        receipt["analysis"][name] = {"rc": rc, "out": str(out), "status": st}
    receipt["acc_label_caveat"] = any(x["acc_labels"] != "LABELLED" for x in audits.values())
    ok = all(v["rc"] == 0 and v["status"] == "OK" for v in receipt["analysis"].values())
    receipt["status"] = "OK" if ok else "ANALYSIS_NOT_OK"
    receipt["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write(a.receipt, receipt)
    print(json.dumps({"status": receipt["status"], "analysis": receipt["analysis"],
                      "acc_label_caveat": receipt["acc_label_caveat"]}))
    return 0 if ok else 9


def _write(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.exit(main())
