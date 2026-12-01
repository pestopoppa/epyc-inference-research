from __future__ import annotations

from pathlib import Path

import pytest

from . import prune_closure as pc

RESEARCH = Path(__file__).resolve().parents[4]
ROOT = Path("/workspace")


def _tree(tmp_path: Path) -> tuple[Path, dict]:
    base = tmp_path / "scripts/kernel_rnd/autokernel"
    (base / "loop").mkdir(parents=True)
    for p in (base / "__init__.py", base / "loop/__init__.py"):
        p.write_text("")
    (base / "loop/a.py").write_text("def f():\n    from . import b\n")
    (base / "loop/b.py").write_text("import importlib\nimportlib.import_module('autokernel.loop.c')\n")
    (base / "loop/c.py").write_text("")
    (base / "loop/d.py").write_text("ARGV=['python','-m','autokernel.loop.e']\n")
    (base / "loop/e.py").write_text("")
    (base / "loop/f.py").write_text("P='scripts/kernel_rnd/autokernel/loop/g.py'\n")
    (base / "loop/g.py").write_text("")
    (base / "loop/h.py").write_text("")
    return tmp_path, pc.discover(tmp_path)


def test_edge_kinds(tmp_path):
    r, mods = _tree(tmp_path)
    e = lambda m: pc.edges(mods[m], m, mods)  # noqa: E731
    assert "autokernel.loop.b" in e("autokernel.loop.a")  # function-local relative import
    assert "autokernel.loop.c" in e("autokernel.loop.b")  # importlib literal
    assert "autokernel.loop.e" in e("autokernel.loop.d")  # python -m argv
    assert "autokernel.loop.g" in e("autokernel.loop.f")  # path literal argv


def test_discover_skips_nothing_and_names(tmp_path):
    _, mods = _tree(tmp_path)
    assert "autokernel.loop" in mods and "autokernel.loop.h" in mods


def test_live_closure_binds_heads_and_roots():
    if not (ROOT / pc.MANIFEST_REL).exists():
        pytest.skip("INF64 manifest not present")
    res = pc.closure(RESEARCH, ROOT)
    for sha in res["bound_heads"].values():
        assert len(sha) == 40
    c = res["counts"]
    assert "autokernel.loop.campaign" in res["entrypoint_roots"]
    assert c["manifest_roots"] >= 19
    assert c["reachable"] + c["unreachable"] == c["modules_total"]
    assert c["external_root_files"] > 0
    assert set(res["manifest_roots"]) <= set(res["manifest_roots"])
    assert res["deletion"].startswith("none")
    # every retained manifest candidate is reachable by construction
    assert not set(res["manifest_roots"]) & set(res["unreachable"])


def test_deterministic():
    if not (ROOT / pc.MANIFEST_REL).exists():
        pytest.skip("INF64 manifest not present")
    assert pc.closure(RESEARCH, ROOT) == pc.closure(RESEARCH, ROOT)
