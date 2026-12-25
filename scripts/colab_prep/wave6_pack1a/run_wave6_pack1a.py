#!/usr/bin/env python3
"""Wave 6 Pack 1A driver: build bundle; --dry-run runs all 6 boxes against a deterministic mock (no GPU/network)."""
import argparse, json, shutil, sys, tarfile, tempfile
from pathlib import Path

STAGE = Path(__file__).resolve().parent
SRC = STAGE / "bundle_src"
BUNDLE = STAGE / "pack1a_bundle.tar.gz"

def build_bundle(dest=BUNDLE):
    tmp = Path(str(dest) + ".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for p in sorted(SRC.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                ti = tf.gettarinfo(str(p), arcname=str(p.relative_to(SRC)))
                ti.mtime = 0; ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
                with open(p, "rb") as fh:
                    tf.addfile(ti, fh)
    tmp.replace(dest)
    return dest

def dry_run(out_tar, workdir=None, fail_boxes=()):
    base = Path(workdir or tempfile.mkdtemp(prefix="pack1a_dry_"))
    work, out_dir = base / "work", base / "out"
    work.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(build_bundle(), "r:gz") as tf:
        tf.extractall(work)
    sys.path.insert(0, str(work))
    import importlib; W = importlib.import_module("wave6_lib")
    summary = W.run_all(W.MockCtx(), work, out_dir)
    W.pack_out(out_dir, out_tar)
    return summary

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(STAGE / "wave6_pack1a_out.dry.tar.gz"))
    a = ap.parse_args(argv)
    b = build_bundle(); print("bundle:", b, b.stat().st_size, "bytes")
    if a.dry_run:
        s = dry_run(a.out); print(json.dumps(s, indent=1)); print("packed:", a.out)
        return 0 if all(v["status"] == "ok" for v in s.values()) else 1
    print("Upload pack1a_bundle.tar.gz to /content/pack1a_bundle.tar.gz and remote_wave6_pack1a.py to /content/_s4_remote_job.py on Colab (G4/A100-HM); "
          "result: /content/wave6_pack1a_out.tar.gz")
    return 0

if __name__ == "__main__":
    sys.exit(main())
