"""LOOP-61 prune-closure: read-only reachability closure for K3 deletion stages.

Roots = INF64 retained-module manifest + retained campaign.py + loop entrypoints +
cross-repo/dynamic consumers (vidya adapters, coordination, scripts/benchmark).
Edges = AST imports (incl. function-local/lazy, importlib/__import__ literals),
``python -m`` argv, and subprocess/argv path literals. Never deletes anything.
Run fresh at each stage; the output binds both repo HEADs.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

PKG = "autokernel"
REL = Path("scripts/kernel_rnd")  # package parent inside epyc-inference-research
MANIFEST_REL = Path("artifacts/ni08/inf64-source-reachability-review-20261007/exact-reference-disposition.json")
RETAINED_ENTRYPOINTS = ("loop.campaign", "loop.serial_run", "loop.run", "loop.resume", "loop.actor_tools_mcp")
EXTERNAL_ROOT_GLOBS = (  # (repo, glob) read-only consumers
    ("root", "scripts/vidya/adapters/*.py"),
    ("root", "scripts/coordination/**/*.py"),
    ("root", "scripts/autokernel_actor_cli.py"),
    ("research", "scripts/benchmark/*.py"),
)
_M_RE = re.compile(r"-m[\s\"',]+(autokernel(?:\.\w+)+)")
_PATH_RE = re.compile(r"scripts/kernel_rnd/autokernel/([\w/]+?)\.py")
_DOT_RE = re.compile(r"[\"'](autokernel(?:\.\w+)+)[\"']")


def head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def discover(research: Path) -> dict[str, Path]:
    base = research / REL
    mods: dict[str, Path] = {}
    for p in sorted((base / PKG).rglob("*.py")):
        parts = list(p.relative_to(base).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        mods[".".join(parts)] = p
    return mods


def _resolve(name: str, mods: dict[str, Path]) -> str | None:
    while name:
        if name in mods:
            return name
        name = name.rpartition(".")[0]
    return None


def edges(path: Path, modname: str | None, mods: dict[str, Path]) -> set[str]:
    """Modules of the package referenced by this file (any nesting depth)."""
    src = path.read_text(encoding="utf-8", errors="replace")
    out: set[str] = set()

    def add(n: str) -> None:
        r = _resolve(n, mods)
        if r and r != modname:
            out.add(r)
            parent = r.rpartition(".")[0]  # importing a.b.c executes parent packages
            while parent:
                if parent in mods:
                    out.add(parent)
                parent = parent.rpartition(".")[0]

    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None
    is_pkg = path.name == "__init__.py"
    if tree is not None:
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    add(a.name)
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    if modname is None:
                        continue
                    pkg = modname.split(".") if is_pkg else modname.split(".")[:-1]
                    pkg = pkg[: len(pkg) - (n.level - 1)]
                    base = ".".join(pkg + ([n.module] if n.module else []))
                else:
                    base = n.module or ""
                if not base.startswith(PKG):
                    continue
                add(base)
                for a in n.names:
                    add(f"{base}.{a.name}")
            elif isinstance(n, ast.Call):
                f = n.func
                fn = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if (fn in ("import_module", "__import__") and n.args
                        and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
                    add(n.args[0].value)
    for m in _M_RE.findall(src) + _DOT_RE.findall(src):
        add(m)
    for m in _PATH_RE.findall(src):
        add(f"{PKG}." + m.replace("/", "."))
    return out


def manifest_roots(root: Path, mods: dict[str, Path]) -> tuple[set[str], list[str]]:
    d = json.loads((root / MANIFEST_REL).read_text())
    roots: set[str] = set()
    extra: list[str] = []
    for row in d["rows"]:
        for key in ("candidate", "paired_test", "test"):
            ent = row.get(key)
            if not isinstance(ent, dict):
                continue
            rel = ent["path"].removeprefix("scripts/kernel_rnd/")
            m = rel.removesuffix(".py").replace("/", ".")
            if rel.endswith(".py") and m in mods:
                roots.add(m)
            else:
                extra.append(ent["path"])
        ad = row.get("adjacent_data")
        if isinstance(ad, dict):
            extra.append(ad["path"])
    return roots, extra


def _is_test(m: str) -> bool:
    return m.rsplit(".", 1)[-1].startswith("test_") or m.endswith(".conftest")


def closure(research: Path, root: Path) -> dict:
    mods = discover(research)
    graph = {m: edges(p, m, mods) for m, p in mods.items()}
    mroots, extra = manifest_roots(root, mods)
    ep = {f"{PKG}.{e}" for e in RETAINED_ENTRYPOINTS if f"{PKG}.{e}" in mods}
    ext_roots: dict[str, list[str]] = {}
    repos = {"root": root, "research": research}
    for repo, pat in EXTERNAL_ROOT_GLOBS:
        for p in sorted(repos[repo].glob(pat)):
            if p.is_file():
                es = edges(p, None, mods)
                if es:
                    ext_roots[f"{repo}:{p.relative_to(repos[repo])}"] = sorted(es)
    all_roots = set(mroots) | ep | {m for v in ext_roots.values() for m in v}
    seen: set[str] = set()
    stack = sorted(all_roots)
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        stack.extend(graph.get(m, ()))
    unreachable = sorted(set(mods) - seen)
    return {
        "schema": "epyc.loop61.prune-closure/v1",
        "bound_heads": {"epyc-inference-research": head(research), "epyc-root": head(root)},
        "manifest": str(MANIFEST_REL),
        "counts": {
            "modules_total": len(mods), "reachable": len(seen), "unreachable": len(unreachable),
            "reachable_nontest": sum(not _is_test(m) for m in seen),
            "unreachable_nontest": sum(not _is_test(m) for m in unreachable),
            "manifest_roots": len(mroots), "entrypoint_roots": len(ep),
            "external_root_files": len(ext_roots), "manifest_nonmodule_retained": len(set(extra)),
        },
        "retained_nonmodule_files": sorted(set(extra)),
        "entrypoint_roots": sorted(ep),
        "manifest_roots": sorted(mroots),
        "external_roots": ext_roots,
        "unreachable": unreachable,
        "deletion": "none (report only; unreachable is a candidate list, not approval)",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", default="/workspace/repos/epyc-inference-research")
    ap.add_argument("--root", default="/workspace")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = closure(Path(a.research), Path(a.root))
    txt = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
