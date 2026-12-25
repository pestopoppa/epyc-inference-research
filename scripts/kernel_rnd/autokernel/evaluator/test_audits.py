"""Direct coverage of the extracted evaluator audits and their public wrappers."""

from functools import partial
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from autokernel import schemas  # noqa: E402
from autokernel.evaluator import (  # noqa: E402
    api, audits, c3_epyc_suite, controls, correctness, devices, integrity, recipes, surface,
)


def _path(module):
    return Path(module.__file__)


def _bound_source(module, body="    pass"):
    return f"MODULE_ID = {module.MODULE_ID!r}\ndef check():\n{body}\n"


_recipe_audit = partial(
    audits.audit_recipe_no_execution_paths, default_path=_path(recipes),
    self_rel_path=recipes._SELF_REL_PATH, module_hashes=recipes._MODULE_HASHES)

_DEVICE_CLEAN = (
    "BACKEND = 'example'\n"
    "def check_device_evidence(log):\n"
    "    return devices.check_device_names([log])\n"
)
_DEVICE_ARGS = {"expected_backend": "example", "identity_functions": ("check_device_evidence",)}


@pytest.mark.parametrize(
    "direct,wrapper,clean,violation,reason",
    [
        pytest.param(
            partial(audits.audit_no_write_or_process_paths,
                    default_path=_path(api), default_module_id=api.MODULE_ID,
                    module_id=api.MODULE_ID),
            partial(api.audit_no_write_or_process_paths, module_id=api.MODULE_ID),
            _bound_source(api), _bound_source(api, "    open('output', 'w')"),
            "line 3: calls open()", id="api"),
        pytest.param(
            partial(audits.audit_surface_module_is_read_only, default_path=_path(surface)),
            surface.audit_surface_module_is_read_only,
            "path.open('rb')\n", "path.open(mode)\n",
            "line 1: open() with a non-literal mode cannot be audited", id="surface"),
        pytest.param(
            partial(audits.audit_integrity_no_write_or_process_paths,
                    default_path=_path(integrity), module_id=integrity.MODULE_ID),
            integrity.audit_no_write_or_process_paths,
            _bound_source(integrity, "    path.open('rb')"),
            _bound_source(integrity, "    path.open()"),
            "line 3: .open() with mode None; only a literal read mode from "
            "['br', 'r', 'rb', 'rt', 'tr'] is permitted", id="integrity"),
        pytest.param(
            partial(audits.audit_delegates_device_vocabulary, **_DEVICE_ARGS),
            partial(devices.audit_delegates_device_vocabulary, **_DEVICE_ARGS),
            _DEVICE_CLEAN, _DEVICE_CLEAN + "DEVICES = ('MI210',)\n",
            "line 4: a collection literal names the device 'MI210'. Device names live in "
            "`evaluator/devices.py`; a second copy diverges from the first and one of the "
            "two then grades a lane by a stale table. Scope makes no difference — a table "
            "inside the checker is the same table", id="devices"),
        pytest.param(
            _recipe_audit, recipes.audit_no_execution_paths,
            "value = 1\n", "value = ambient.environ\n",
            "line 1: reads .environ — the emitted env must be fully declared, or "
            "argv_sha256 becomes a function of the invoking shell", id="recipes"),
        pytest.param(
            partial(audits.audit_no_write_or_process_paths_for_module,
                    default_path=_path(controls), module_id=controls.MODULE_ID),
            controls.audit_no_write_or_process_paths,
            _bound_source(controls), _bound_source(controls, "    path.write_text('data')"),
            "line 3: calls .write_text()", id="controls"),
    ],
)
def test_direct_sources_and_wrapper_parity(direct, wrapper, clean, violation, reason):
    assert direct(clean).outcome == schemas.PASS
    assert direct(violation) == schemas.Check(schemas.FAIL, (reason,))
    assert direct("def (:\n").outcome == schemas.COULD_NOT_CHECK
    for source in (clean, violation, "def (:\n", ""):
        assert direct(source) == wrapper(source)


@pytest.mark.parametrize(
    "module,direct,wrapper,clean,violation,reason",
    [
        (correctness, partial(audits.audit_no_write_or_process_paths_for_module,
                              module_id=correctness.MODULE_ID),
         correctness.audit_no_write_or_process_paths, _bound_source(correctness),
         "import subprocess\n", "line 1: imports 'subprocess'"),
        (c3_epyc_suite, audits.audit_c3_no_execution_paths, c3_epyc_suite.audit_no_execution_paths,
         "def check():\n    pass\n", "import torch\npath.write_bytes(data)\n",
         "execution/write-capable paths found: ['torch', 'write_bytes']"),
    ],
    ids=("correctness", "c3_epyc_suite"),
)
def test_path_only_wrapper_parity(
        module, direct, wrapper, clean, violation, reason, tmp_path, monkeypatch):
    subject = tmp_path / "subject.py"
    monkeypatch.setattr(module, "__file__", str(subject))
    for source, expected in ((clean, schemas.Check(schemas.PASS)),
                             (violation, schemas.Check(schemas.FAIL, (reason,)))):
        subject.write_text(source, encoding="utf-8")
        assert direct(source, default_path=subject) == expected
        assert wrapper() == direct(default_path=subject) == expected


@pytest.mark.parametrize(
    "wrapper,direct",
    [
        (api.audit_no_write_or_process_paths,
         partial(audits.audit_no_write_or_process_paths,
                 default_path=_path(api), default_module_id=api.MODULE_ID)),
        (surface.audit_surface_module_is_read_only,
         partial(audits.audit_surface_module_is_read_only, default_path=_path(surface))),
        (integrity.audit_no_write_or_process_paths,
         partial(audits.audit_integrity_no_write_or_process_paths,
                 default_path=_path(integrity), module_id=integrity.MODULE_ID)),
        (recipes.audit_no_execution_paths, _recipe_audit),
        (controls.audit_no_write_or_process_paths,
         partial(audits.audit_no_write_or_process_paths_for_module,
                 default_path=_path(controls), module_id=controls.MODULE_ID)),
        (correctness.audit_no_write_or_process_paths,
         partial(audits.audit_no_write_or_process_paths_for_module,
                 default_path=_path(correctness), module_id=correctness.MODULE_ID)),
        (c3_epyc_suite.audit_no_execution_paths,
         partial(audits.audit_c3_no_execution_paths, default_path=_path(c3_epyc_suite))),
    ],
)
def test_default_source_parity(wrapper, direct):
    assert wrapper() == direct()
    assert direct().outcome == schemas.PASS


def test_unreadable_default_source(tmp_path):
    missing = tmp_path / "missing.py"
    result = audits.audit_no_write_or_process_paths(
        default_path=missing, default_module_id=api.MODULE_ID)
    assert result.outcome == schemas.COULD_NOT_CHECK
    assert result.reasons[0].startswith(f"could not read {missing}: ")


def test_c3_preserves_source_errors(tmp_path):
    missing = tmp_path / "missing.py"
    with pytest.raises(OSError):
        audits.audit_c3_no_execution_paths(default_path=missing)
    with pytest.raises(SyntaxError):
        audits.audit_c3_no_execution_paths("def (:\n", default_path=missing)
