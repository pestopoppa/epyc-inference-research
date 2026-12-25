"""LOOP-91 D10 C3-12: controller/ must not import scripts.benchmark at top level."""
from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LAZY = {
    "discovery_controller": ("gpu_discovery", "autokernel_progression"),
    "discovery_deployment_factory": ("autokernel_gpu_discovery_beliefs",),
    "gpu_source_adapter": ("autokernel_progression",),
}


def _is_test(p: Path) -> bool:
    return p.name.startswith("test_") or p.name == "conftest.py"


class NoBenchmarkCycles(unittest.TestCase):
    def test_no_top_level_benchmark_imports(self):
        bad = []
        for p in sorted(HERE.rglob("*.py")):
            if _is_test(p):
                continue
            for node in ast.parse(p.read_text()).body:
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("scripts.benchmark"):
                    bad.append((p.name, node.lineno))
                elif isinstance(node, ast.Import) and any(
                        a.name.startswith("scripts.benchmark") for a in node.names):
                    bad.append((p.name, node.lineno))
        self.assertEqual(bad, [])

    def test_fresh_import_does_not_load_benchmark(self):
        pkg = "scripts.kernel_rnd.autokernel.controller"
        for mod in LAZY:
            code = (f"import sys, {pkg}.{mod} as m\n"
                    "bad=[k for k in sys.modules if k.startswith('scripts.benchmark.')]\n"
                    "assert not bad, bad\n")
            r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, (mod, r.stderr[-800:]))

    def test_lazy_attrs_and_monkeypatch(self):
        code = (
            "import importlib, sys\n"
            f"pkg='scripts.kernel_rnd.autokernel.controller'\n"
            f"lazy={LAZY!r}\n"
            "from unittest import mock\n"
            "for mod, names in lazy.items():\n"
            "    m = importlib.import_module(pkg+'.'+mod)\n"
            "    for n in names:\n"
            "        assert n not in vars(m)\n"
            "        sentinel = object()\n"
            "        with mock.patch.object(m, n, sentinel):\n"
            "            assert getattr(m, n) is sentinel\n"
            "        real = getattr(m, n)\n"
            "        assert real.__name__.startswith('scripts.benchmark.')\n"
            "    try:\n"
            "        m.nope\n"
            "    except AttributeError:\n"
            "        pass\n"
            "    else:\n"
            "        raise SystemExit('no AttributeError')\n")
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-1200:])

    def test_in_process_patch_reaches_module_use(self):
        from . import gpu_source_adapter as A
        sentinel = mock.Mock()
        with mock.patch.object(A, "autokernel_progression", sentinel):
            self.assertIs(A.autokernel_progression, sentinel)


if __name__ == "__main__":
    unittest.main()
