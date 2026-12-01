#!/usr/bin/env python3
"""INK2-MEAS-2 launcher: Inkling-2-Mini AD-IQ4_XS & AD-IQ3_S vs ggml-org IQ4_NL on CPU quarter q0-q2."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

MODELS_ROOT = Path("/mnt/raid0/llm/models")
QUARTER_CPUS = "0-71"  # q0-q2 (not 72-95 / q3)
THREADS = 72
ARMS = {
    "AD-IQ4_XS": {"patterns": ["*AD-IQ4_XS*.gguf", "*AD_IQ4_XS*.gguf"], "owner": "AtomicChat"},
    "AD-IQ3_S": {"patterns": ["*AD-IQ3_S*.gguf", "*AD_IQ3_S*.gguf"], "owner": "AtomicChat"},
    "IQ4_NL": {"patterns": ["*Inkling-2-Mini*IQ4_NL*.gguf"], "owner": "ggml-org"},
}
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261130/INK2-MEAS-2-PREP.json"


def audit_disk(root: Path = MODELS_ROOT) -> dict:
    res = {}
    for arm, spec in ARMS.items():
        found = []
        if root.is_dir():
            for pat in spec["patterns"]:
                found += [p for p in root.rglob(pat) if "refusal" not in p.name]
        found = sorted(set(found))
        res[arm] = {"present": bool(found), "files": [str(p) for p in found],
                    "bytes": sum(p.stat().st_size for p in found)}
    return res


def other_inkling_files(root: Path = MODELS_ROOT) -> list[dict]:
    if not root.is_dir():
        return []
    return [{"path": str(p), "bytes": p.stat().st_size} for p in sorted(root.rglob("*nkling*.gguf"))]


def build_commands(audit: dict, bench: str) -> list[dict]:
    cmds = []
    for arm, a in audit.items():
        path = a["files"][0] if a["files"] else f"<MISSING:{arm}>"
        for d in (0, 8192):
            cmds.append({"arm": arm, "depth": d, "reps": 3, "ready": a["present"], "command": [
                "taskset", "-c", QUARTER_CPUS, bench, "-m", path, "-t", str(THREADS),
                "-p", "0", "-n", "128", "-d", str(d)]})
    cmds.append({"arm": "KLD-vs-Q8_0", "note": "KLD against our own Q8_0 logits; AtomicChat table only picks arms",
                 "booking": "measured rate + 25 percent"})
    return cmds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    ap.add_argument("--bench", default="/workspace/repos/epyc-llama/build/bin/llama-bench")
    args = ap.parse_args(argv)
    audit = audit_disk(args.models_root)
    missing = [k for k, v in audit.items() if not v["present"]]
    report = {"id": "INK2-MEAS-2-PREP", "dry_run": args.dry_run, "quarter": "q0-q2", "cpus": QUARTER_CPUS,
              "disk_audit": audit, "missing_arms": missing,
              "other_inkling_gguf": other_inkling_files(args.models_root),
              "commands": build_commands(audit, args.bench), "live_executed": False,
              "ready": not missing}
    if args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"dry-run OK: missing={missing} -> {args.out}")
        return 0
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        raise SystemExit("REFUSED: live execution requires WINDOW_CONFIRMED=1")
    if missing:
        raise SystemExit(f"REFUSED: GGUFs missing on disk: {missing}")
    print("live guard passed; commands validated", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
