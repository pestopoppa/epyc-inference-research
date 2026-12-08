#!/usr/bin/env python3
"""Offline validator for the Colab packages. Reads files only; never imports torch or touches a GPU."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import make_notebooks  # noqa: E402

REQUIRED = ("id", "script", "target", "checkpoint", "export", "local_validation")


def validate_manifest(m: dict) -> list[str]:
    errs = [f"missing key {k}" for k in REQUIRED if k not in m]
    if errs:
        return errs
    ck, lv = m["checkpoint"], m["local_validation"]
    if not (ck["every_s"] <= cc.CKPT_EVERY_S and ck["session_stop_h"] <= cc.SESSION_STOP_H
            and ck["flush_deadline_h"] <= cc.FLUSH_DEADLINE_H and ck["hard_cap_h"] == 24
            and ck["keep_generations"] >= 2 and ck["resume"] == "fail_closed"
            and set(cc.STATE_KEYS) <= set(ck["state"])):
        errs.append("24h checkpoint/resume contract violated")
    if not (0 < lv["kld_max_mean"] <= 0.005 and lv["min_abba_cycles"] >= 3
            and {"MI210", "ZEN5"} <= set(lv["devices"])
            and {"decode_tok_s", "prefill_tok_s", "kld_mean"} <= set(lv["receipt_fields"])):
        errs.append("local KLD/ABBA gate incomplete")
    if m["export"]["format"] != "gguf" or m["export"]["sha256"] is not True:
        errs.append("export must be GGUF + SHA-256")
    if "FT1" in m["id"]:
        try:
            cc.check_target([m["target"]["model_id"], *(d["model_id"] for d in m["drafters"].values())])
        except cc.GateError as exc:
            errs.append(str(exc))
    if "BLOCK16" in m["id"]:
        if (m["export"].get("require_block_size") != 16
                or m["export"].get("metadata", {}).get("dflash.block_size") != 16):
            errs.append("dflash.block_size=16 metadata requirement missing")
        if m["phase1"]["ceiling_g4h"] > 1.0 or m["phase2"]["requires"] != "phase1 GO":
            errs.append("phase gating violated")
    return errs


def validate_script(path: Path) -> list[str]:
    """Static zero-local-GPU check: no top-level ML imports, and main() calls the Colab guard."""
    tree = ast.parse(path.read_text())
    errs = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(n.split(".")[0] in ("torch", "transformers", "vllm") for n in names):
                errs.append(f"{path.name}: top-level ML import")
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    if main is None or "require_colab" not in ast.unparse(main):
        errs.append(f"{path.name}: main() lacks require_colab guard")
    return errs


def validate_all() -> list[str]:
    errs = []
    paths = sorted((HERE / "manifests").glob("*.manifest.json"))
    if len(paths) != 2:
        errs.append(f"expected 2 manifests, found {len(paths)}")
    for p in paths:
        m = json.loads(p.read_text())
        errs += [f"{p.name}: {e}" for e in validate_manifest(m)]
    for s in make_notebooks.SCRIPTS:
        errs += validate_script(HERE / s)
        nb = (HERE / s).with_suffix(".ipynb")
        if not nb.exists() or nb.read_text() != make_notebooks.render(s):
            errs.append(f"{nb.name}: stale or missing (run make_notebooks.py)")
    return errs


if __name__ == "__main__":
    problems = validate_all()
    print("\n".join(problems) or "PASS")
    sys.exit(1 if problems else 0)
