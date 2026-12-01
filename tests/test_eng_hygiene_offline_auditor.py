"""Unit and real-surface audit tests for scripts/benchmark/eng_hygiene_offline_auditor.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = WORKTREE_ROOT / "scripts" / "benchmark" / "eng_hygiene_offline_auditor.py"

_SPEC = importlib.util.spec_from_file_location("eng_hygiene_offline_auditor", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
auditor = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = auditor
_SPEC.loader.exec_module(auditor)

_EPHEMERAL_DIR = "/" + "tmp" + "/"
_BELIEF_TAG = "[" + "belief: synthetic]"
_NO_BELIEF_TAG = "[" + "no-belief: synthetic]"


# ---------------------------------------------------------------------------
# PIN-CLOSURE-CHECK unit tests
# ---------------------------------------------------------------------------


def test_parse_installer_pin_files_handles_multiline_and_comments() -> None:
    text = """#!/bin/bash
PIN_FILES=(
  scripts/dashboard/hub_supervisor.sh # main entry
  "scripts/coordination/observer_guard.sh"
  scripts/lib/env.sh
)
"""
    assert auditor.parse_installer_pin_files(text) == [
        "scripts/dashboard/hub_supervisor.sh",
        "scripts/coordination/observer_guard.sh",
        "scripts/lib/env.sh",
    ]
    assert auditor.parse_installer_pin_files("# no array here") == []


def test_has_installer_closure_gate_ignores_comments_and_cron_line_strings() -> None:
    comment_and_cron_only = """#!/bin/bash
# Verify the whole closure here in prose only
PIN_FILES=(scripts/dashboard/hub_supervisor.sh)
LINE_HUB="*/2 * * * * docker exec -u node epyc-root ${PIN_SUP} once >>${LOG} 2>&1"
for f in "${PIN_FILES[@]}"; do
  git -C "$ROOT" cat-file -e "${pin_sha}:${f}"
done
"""
    assert auditor.has_installer_closure_gate(comment_and_cron_only) is False

    real_gate_fn = comment_and_cron_only + '\ncheck_pin_closure "${PIN_FILES[@]}"\n'
    assert auditor.has_installer_closure_gate(real_gate_fn) is True

    pre_cron_exec = comment_and_cron_only + '\nin_ctr "${PIN_SUP}" once\n'
    assert auditor.has_installer_closure_gate(pre_cron_exec) is True


def test_extract_shell_dependencies_resolves_relative_and_guarded_paths() -> None:
    sh = """#!/bin/bash
_OG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_OG_DIR}/../lib/env.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../coordination" && pwd)/daemon_provenance.sh"
QUIET="${HUB_VIEW_QUIET_HOST:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../coordination/quiet_host.py}"
if [[ -f "${QUIET}" ]]; then
  python3 "${QUIET}"
fi
source "${_PROJECT_ROOT}/.env" 2>/dev/null || true
"""
    deps = auditor.extract_shell_dependencies("scripts/dashboard/hub_supervisor.sh", sh)
    by_target = {d.target_rel: d for d in deps}

    assert "scripts/lib/env.sh" in by_target
    assert by_target["scripts/lib/env.sh"].required is True
    assert by_target["scripts/lib/env.sh"].kind == "hard_source"

    assert "scripts/coordination/daemon_provenance.sh" in by_target
    assert by_target["scripts/coordination/daemon_provenance.sh"].required is True

    assert "scripts/coordination/quiet_host.py" in by_target
    assert by_target["scripts/coordination/quiet_host.py"].required is False
    assert by_target["scripts/coordination/quiet_host.py"].kind == "guarded_helper"

    assert all(".env" not in d.target_rel for d in deps)


def test_audit_pin_closure_positive_and_negative_controls(tmp_path: Path) -> None:
    (tmp_path / "scripts/operator").mkdir(parents=True)
    (tmp_path / "scripts/dashboard").mkdir(parents=True)
    (tmp_path / "scripts/coordination").mkdir(parents=True)
    (tmp_path / "scripts/lib").mkdir(parents=True)

    installer = tmp_path / auditor.INSTALLER_REL
    installer.write_text(
        "#!/bin/bash\n"
        "PIN_FILES=(scripts/dashboard/hub_supervisor.sh scripts/dashboard/hub_launch_spec.py "
        "scripts/dashboard/helper_mod.py scripts/coordination/observer_guard.sh scripts/lib/env.sh)\n"
        'check_pin_closure "${PIN_FILES[@]}"\n',
        encoding="utf-8",
    )
    (tmp_path / "scripts/dashboard/hub_supervisor.sh").write_text(
        '#!/bin/bash\n'
        'HUB_SPEC_HELPER="${HUB_SPEC_HELPER:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/hub_launch_spec.py}"\n'
        'source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../coordination" && pwd)/observer_guard.sh"\n',
        encoding="utf-8",
    )
    (tmp_path / "scripts/dashboard/hub_launch_spec.py").write_text(
        "import helper_mod\n",
        encoding="utf-8",
    )
    (tmp_path / "scripts/dashboard/helper_mod.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "scripts/coordination/observer_guard.sh").write_text(
        '#!/bin/bash\n_OG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\nsource "${_OG_DIR}/../lib/env.sh"\n',
        encoding="utf-8",
    )
    (tmp_path / "scripts/lib/env.sh").write_text("#!/bin/bash\nexport E=1\n", encoding="utf-8")

    ok = auditor.audit_pin_closure(tmp_path)
    assert ok["status"] == "PASS"
    assert ok["closure_complete"] is True
    assert ok["missing_required"] == []
    assert ok["missing_guarded_helpers"] == []

    # Negative control: omit transitive env.sh and helper_mod.py
    missing_transitive = auditor.audit_pin_closure(
        tmp_path,
        override_pin_files=[
            "scripts/dashboard/hub_supervisor.sh",
            "scripts/dashboard/hub_launch_spec.py",
            "scripts/coordination/observer_guard.sh",
        ],
    )
    assert missing_transitive["status"] == "FAIL_CLOSURE_INCOMPLETE"
    assert missing_transitive["closure_complete"] is False
    missing_targets = {m["missing_target"] for m in missing_transitive["missing_required"]}
    assert "scripts/lib/env.sh" in missing_targets
    assert "scripts/dashboard/helper_mod.py" in missing_targets

    # Fail-closed when installer is absent
    missing_inst = auditor.audit_pin_closure(tmp_path, installer_rel="scripts/operator/missing.sh")
    assert missing_inst["status"] == "ERROR"
    assert missing_inst["closure_complete"] is False


def test_audit_live_pin_directories_detects_sha_mismatch_and_missing_closure(
    tmp_path: Path,
) -> None:
    pin_base = tmp_path / "pins"
    pin_ok = pin_base / "aaaa1111"
    (pin_ok / "scripts/dashboard").mkdir(parents=True)
    sup = pin_ok / "scripts/dashboard/hub_supervisor.sh"
    sup.write_bytes(b"#!/bin/bash\necho ok\n")
    sup.chmod(0o555)
    sha_ok = hashlib.sha256(sup.read_bytes()).hexdigest()
    (pin_ok / "SHA256SUMS").write_text(
        f"{sha_ok}  scripts/dashboard/hub_supervisor.sh\n", encoding="utf-8"
    )
    (pin_ok / "PINNED.txt").write_text("pinned_sha=aaaa1111\n", encoding="utf-8")
    pin_ok.chmod(0o555)

    pin_bad = pin_base / "bbbb2222"
    (pin_bad / "scripts/dashboard").mkdir(parents=True)
    sup_bad = pin_bad / "scripts/dashboard/hub_supervisor.sh"
    sup_bad.write_text(
        '#!/bin/bash\nsource "$(cd "$(dirname "${BASH_SOURCE[0]}")/../coordination" && pwd)/observer_guard.sh"\n',
        encoding="utf-8",
    )
    (pin_bad / "SHA256SUMS").write_text(
        ("0" * 64) + "  scripts/dashboard/hub_supervisor.sh\n", encoding="utf-8"
    )
    (pin_bad / "PINNED.txt").write_text("pinned_sha=bbbb2222\n", encoding="utf-8")

    try:
        res = auditor.audit_live_pin_directories(pin_base)
    finally:
        pin_ok.chmod(0o755)

    assert res["present"] is True
    assert res["pins_audited"] == 2
    assert res["pins_with_incomplete_closure"] == 1
    assert res["pins_with_sha_errors"] == 1


def test_audit_install_manifest_closure_flags_shell_and_python_gaps(tmp_path: Path) -> None:
    (tmp_path / "scripts/coordination/rowflow").mkdir(parents=True)
    (tmp_path / "scripts/coordination/rowflow/filler.sh").write_text(
        '#!/bin/bash\n[ -r "$(dirname "$SELF")/hook.sh" ] && source "$(dirname "$SELF")/hook.sh"\n',
        encoding="utf-8",
    )
    (tmp_path / "scripts/coordination/rowflow/hook.sh").write_text("echo hook\n", encoding="utf-8")
    (tmp_path / "scripts/coordination/rowflow/mod_a.py").write_text(
        "import mod_b\n", encoding="utf-8"
    )
    (tmp_path / "scripts/coordination/rowflow/mod_b.py").write_text("Y = 2\n", encoding="utf-8")

    (tmp_path / auditor.INSTALL_MANIFEST_REL).write_text(
        "bin/rowflow/filler.sh scripts/coordination/rowflow/filler.sh engine\n"
        "bin/rowflow/mod_a.py scripts/coordination/rowflow/mod_a.py hot\n",
        encoding="utf-8",
    )

    res = auditor.audit_install_manifest_closure(tmp_path)
    assert res["status"] == "GAPS_FOUND"
    assert len(res["python_import_gaps"]) == 1
    assert res["python_import_gaps"][0]["module"] == "mod_b"
    assert len(res["shell_source_gaps"]) == 1
    assert res["shell_source_gaps"][0]["missing_target"] == "scripts/coordination/rowflow/hook.sh"


# ---------------------------------------------------------------------------
# WG-TOOLPERM-DRIFT unit tests
# ---------------------------------------------------------------------------


def test_audit_wg_toolperm_drift_positive_and_negative_controls(tmp_path: Path) -> None:
    orch = tmp_path / "orch"
    (orch / "orchestration/tools").mkdir(parents=True)
    (orch / "src/registry").mkdir(parents=True)

    (orch / "orchestration/tools/executor.py").write_text(
        "class ToolRegistry:\n"
        "    ROLE_PERMISSIONS = {\n"
        '        "worker_general": {"web", "data", "math"},\n'
        '        "frontdoor": {"web", "data"},\n'
        "    }\n",
        encoding="utf-8",
    )
    (orch / "orchestration/model_registry.yaml").write_text(
        "roles:\n"
        "  frontdoor:\n"
        "    tool_permissions:\n"
        "      web_access: true\n"
        "      allowed_categories: [web, data]\n"
        "  worker_general:\n"
        "    tool_permissions:\n"
        "      web_access: false\n"
        "      allowed_categories: [data, math]\n"
        "  architect_general:\n"
        "    description: omitted tool_permissions\n",
        encoding="utf-8",
    )
    (orch / "src/registry/tool_registry.py").write_text(
        "class ToolRegistry:\n"
        "    def load_permissions_from_registry(self, path):\n"
        "        if perms:\n"
        "            self.set_role_permissions(role_name, perms)\n"
        "    def _can_use_tool_cascading(self, role, tool_name):\n"
        "        all_tools = frozenset(self._tools.keys())\n"
        "        return resolve_policy_chain(chain, all_tools)\n",
        encoding="utf-8",
    )

    bad = auditor.audit_wg_toolperm_drift(orch)
    assert bad["status"] == "DRIFT_DETECTED"
    assert len(bad["web_drifts"]) == 1
    assert bad["web_drifts"][0]["role"] == "worker_general"
    assert bad["web_drifts"][0]["executor_grants_web"] is True
    assert bad["web_drifts"][0]["registry_effective_web"] is False
    assert bad["unrestricted_roles_missing_tool_permissions"] == ["architect_general"]
    assert bad["tool_registry_loader"]["cascading_empty_chain_fail_open"] is True

    # Align executor, populate architect_general, and enforce deny-default in loader
    (orch / "orchestration/tools/executor.py").write_text(
        "class ToolRegistry:\n"
        "    ROLE_PERMISSIONS = {\n"
        '        "worker_general": {"data", "math"},\n'
        '        "frontdoor": {"web", "data"},\n'
        "    }\n",
        encoding="utf-8",
    )
    (orch / "orchestration/model_registry.yaml").write_text(
        "roles:\n"
        "  frontdoor:\n"
        "    tool_permissions:\n"
        "      web_access: true\n"
        "      allowed_categories: [web, data]\n"
        "  worker_general:\n"
        "    tool_permissions:\n"
        "      web_access: false\n"
        "      allowed_categories: [data, math]\n"
        "  architect_general:\n"
        "    tool_permissions:\n"
        "      web_access: false\n"
        "      allowed_categories: [data]\n",
        encoding="utf-8",
    )
    (orch / "src/registry/tool_registry.py").write_text(
        "class ToolRegistry:\n"
        "    def load_permissions_from_registry(self, path):\n"
        "        if perms:\n"
        "            self.set_role_permissions(role_name, perms)\n"
        "    def _can_use_tool_cascading(self, role, tool_name):\n"
        "        if role not in self._permissions:\n"
        "            return False\n"
        "        all_tools = frozenset(self._tools.keys())\n"
        "        return resolve_policy_chain(chain, all_tools)\n",
        encoding="utf-8",
    )

    clean = auditor.audit_wg_toolperm_drift(orch)
    assert clean["status"] == "CLEAN"
    assert clean["web_drifts"] == []
    assert clean["category_drifts"] == []
    assert clean["unrestricted_roles_count"] == 0


def test_parse_executor_role_permissions_fails_closed_when_absent(tmp_path: Path) -> None:
    bad_file = tmp_path / "executor.py"
    bad_file.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ROLE_PERMISSIONS"):
        auditor.parse_executor_role_permissions(bad_file)


# ---------------------------------------------------------------------------
# JSON hygiene & CLI tests
# ---------------------------------------------------------------------------


def test_json_hygiene_rejects_tmp_digits_belief_tags_and_pushed_true() -> None:
    bad_tmp = {"pushed": False, "path": _EPHEMERAL_DIR + "leak.json"}
    assert "ephemeral_tmp_path_detected" in auditor.check_json_hygiene(bad_tmp)

    long_digits = "9" * 14
    bad_digits = {"pushed": False, "id": long_digits}
    assert "numeric_12_to_19_digit_token_detected" in auditor.check_json_hygiene(bad_digits)

    bad_belief = {"pushed": False, "note": _BELIEF_TAG}
    assert "quarantined_vidya_belief_tag_detected" in auditor.check_json_hygiene(bad_belief)

    bad_no_belief = {"pushed": False, "note": _NO_BELIEF_TAG}
    assert "quarantined_vidya_belief_tag_detected" in auditor.check_json_hygiene(bad_no_belief)

    bad_pushed = {"pushed": True}
    assert "pushed_must_be_false" in auditor.check_json_hygiene(bad_pushed)

    rounded = auditor._round_floats({"ratio": 0.123456789}, decimals=6)
    assert rounded["ratio"] == 0.123457


def test_cli_self_test_and_strict_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    epyc = Path("epyc")
    orch = Path("orch")
    pins = Path("pins")
    (epyc / "scripts/operator").mkdir(parents=True)
    (epyc / "scripts/dashboard").mkdir(parents=True)
    (epyc / "scripts/coordination").mkdir(parents=True)
    (epyc / "scripts/lib").mkdir(parents=True)
    (epyc / auditor.INSTALLER_REL).write_text(
        "#!/bin/bash\nPIN_FILES=(scripts/dashboard/hub_supervisor.sh scripts/coordination/observer_guard.sh scripts/lib/env.sh)\n"
        'check_pin_closure "${PIN_FILES[@]}"\n',
        encoding="utf-8",
    )
    (epyc / "scripts/dashboard/hub_supervisor.sh").write_text(
        '#!/bin/bash\nsource "$(cd "$(dirname "${BASH_SOURCE[0]}")/../coordination" && pwd)/observer_guard.sh"\n',
        encoding="utf-8",
    )
    (epyc / "scripts/coordination/observer_guard.sh").write_text(
        '#!/bin/bash\nsource "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"\n',
        encoding="utf-8",
    )
    (epyc / "scripts/lib/env.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (epyc / auditor.INSTALL_MANIFEST_REL).write_text("", encoding="utf-8")

    (orch / "orchestration/tools").mkdir(parents=True)
    (orch / "src/registry").mkdir(parents=True)
    (orch / auditor.EXECUTOR_REL).write_text(
        'ROLE_PERMISSIONS = {"worker_general": {"data"}}\n', encoding="utf-8"
    )
    (orch / auditor.MODEL_REGISTRY_REL).write_text(
        "roles:\n  worker_general:\n    tool_permissions:\n      web_access: false\n      allowed_categories: [data]\n",
        encoding="utf-8",
    )
    (orch / auditor.TOOL_REGISTRY_REL).write_text(
        "def _can_use_tool_cascading(self, role, tool):\n"
        "    if role not in self._permissions:\n"
        "        return False\n",
        encoding="utf-8",
    )

    out_path = Path("out/receipt.json")
    rc = auditor.main(
        [
            "--epyc-root",
            str(epyc),
            "--orch-root",
            str(orch),
            "--pin-base",
            str(pins),
            "--self-test",
            "--strict",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["pushed"] is False
    assert written["json_hygiene"]["clean"] is True
    assert written["self_test"]["all_passed"] is True


# ---------------------------------------------------------------------------
# Live read-only repo surface verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path("/workspace/scripts/operator/install_supervision_cron_20260916.sh").is_file()
    or not Path("/workspace/repos/epyc-orchestrator/orchestration/tools/executor.py").is_file(),
    reason="host epyc-root / epyc-orchestrator checkouts not mounted",
)
def test_real_repo_surfaces_audit_detects_open_gaps_read_only() -> None:
    report = auditor.run_full_audit(include_self_test=True)
    assert report["inference_executed"] is False
    assert report["live_server_calls"] == 0
    assert report["pushed"] is False
    assert report["json_hygiene"]["clean"] is True
    assert report["self_test"]["all_passed"] is True

    pin_audit = report["audits"]["pin_closure_check"]
    assert pin_audit["installer_has_closure_gate"] is False
    assert any(
        m["missing_target"] == "scripts/coordination/quiet_host.py"
        for m in pin_audit["missing_guarded_helpers"]
    )

    wg_audit = report["audits"]["wg_toolperm_drift"]
    assert wg_audit["status"] == "DRIFT_DETECTED"
    assert any(d["role"] == "worker_general" for d in wg_audit["web_drifts"])
    assert wg_audit["unrestricted_roles_count"] >= 10
