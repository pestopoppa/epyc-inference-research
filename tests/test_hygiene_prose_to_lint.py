"""Unit and corpus smoke tests for scripts/checks/hygiene_prose_to_lint.py."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "checks" / "hygiene_prose_to_lint.py"

_SPEC = importlib.util.spec_from_file_location("hygiene_prose_to_lint", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
lint = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = lint
_SPEC.loader.exec_module(lint)

_EPHEMERAL_DIR = "/" + "tmp"
_BELIEF_PREFIX = "[" + "belief:"
_NO_BELIEF_PREFIX = "[" + "no-belief:"


def _rules(findings: list) -> list[str]:
    return [f.rule for f in findings]


# ---------------------------------------------------------------------------
# HYG001: broad-process-pattern-kill
# ---------------------------------------------------------------------------

def test_hyg001_flags_shell_and_python_pattern_kills() -> None:
    sh = """#!/bin/bash
pkill -f llama-server
pgrep -af uvicorn
sudo killall sd-server
"""
    sh_findings = lint.scan_shell_text(sh, "bad.sh", {"HYG001"})
    assert len(sh_findings) == 3
    assert all(f.rule == "HYG001" for f in sh_findings)
    assert "INC-20260731-broad-process-pattern-kills" in sh_findings[0].incidents

    py = """import os, subprocess
subprocess.run(["pkill", "-f", "llama-server"])
subprocess.Popen(["pgrep", "worker"])
os.system("killall llama-bench")
"""
    py_findings = lint.scan_python_text(py, "bad.py", {"HYG001"})
    assert len(py_findings) == 3
    assert all(f.rule == "HYG001" for f in py_findings)


def test_hyg001_allows_pid_scoped_and_prose_comments() -> None:
    sh = """#!/bin/bash
# Never run pkill -f llama-server here!
echo "do not use pgrep -af"
command -v pgrep >/dev/null
cat <<'EOF'
pkill -f example_in_heredoc
EOF
pgrep -P "$parent_pid"
pgrep -F /run/llama.pid
kill -TERM "$child_pid"
ps -p "$child_pid" -o pid=
"""
    assert lint.scan_shell_text(sh, "ok.sh", {"HYG001"}) == []

    py = '''"""Never use pkill -f or killall."""
import subprocess
def check(pid: int) -> None:
    subprocess.run(["pgrep", "-P", str(pid)])
'''
    assert lint.scan_python_text(py, "ok.py", {"HYG001"}) == []


# ---------------------------------------------------------------------------
# HYG002: stale-llama-build-bin-or-ldd-proof
# ---------------------------------------------------------------------------

def test_hyg002_flags_stale_build_bin_and_ldd_hip() -> None:
    sh = """#!/bin/bash
BIN="/mnt/raid0/llm/llama.cpp/build/bin/llama-server"
GPU_BIN="/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-bench"
IK_BIN="/mnt/raid0/llm/ik_llama.cpp/build/bin/llama-cli"
ldd /mnt/raid0/llm/kernels/production/gpu/llama-server
ldd "$MY_BIN" | grep -i hip
"""
    findings = lint.scan_shell_text(sh, "bad_bin.sh", {"HYG002"})
    assert len(findings) == 5
    assert all(f.rule == "HYG002" for f in findings)

    py = """import subprocess
SERVER = "/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-server"
subprocess.run(["ldd", "/mnt/raid0/llm/kernels/production/gpu/llama-server"])
"""
    py_findings = lint.scan_python_text(py, "bad_bin.py", {"HYG002"})
    assert len(py_findings) == 2


def test_hyg002_allows_kernel_store_experimental_and_verifier() -> None:
    sh = """#!/bin/bash
PROD="/mnt/raid0/llm/kernels/production/gpu/llama-server"
EXP="/mnt/raid0/llm/llama.cpp-experimental/build-hip/bin/llama-server"
export LD_LIBRARY_PATH="/mnt/raid0/llm/kernels/production/gpu:${LD_LIBRARY_PATH:-}"
/workspace/repos/epyc-inference-research/scripts/utils/verify_ggml_linkage.sh "$EXP"
ldd /usr/bin/python3
"""
    assert lint.scan_shell_text(sh, "ok_bin.sh", {"HYG002"}) == []
    verifier_sh = 'ldd "$BIN" | grep libggml-hip\n'
    assert lint.scan_shell_text(verifier_sh, "scripts/utils/verify_ggml_linkage.sh", {"HYG002"}) == []


# ---------------------------------------------------------------------------
# HYG003: frozen-kernel-mutation-or-hook-bypass
# ---------------------------------------------------------------------------

def test_hyg003_flags_git_clean_noverify_frozen_mutation_and_piped_gate() -> None:
    sh = """#!/bin/bash
git clean -fdx
git commit --no-verify -m "skip hooks"
cp /tmp_bin /mnt/raid0/llm/kernels/production/gpu/llama-server
cmake -B /mnt/raid0/llm/llama.cpp/build-hip
python3 scripts/handoffs/index_state.py --check | tail -1
"""
    findings = lint.scan_shell_text(sh, "bad_git.sh", {"HYG003"})
    assert len(findings) == 5
    assert all(f.rule == "HYG003" for f in findings)

    py = """import shutil, subprocess
subprocess.run(["git", "push", "--no-verify"])
shutil.rmtree("/mnt/raid0/llm/kernels/production/cpu")
"""
    py_findings = lint.scan_python_text(py, "bad_git.py", {"HYG003"})
    assert len(py_findings) == 2


def test_hyg003_allows_dry_run_pipefail_and_experimental_builds() -> None:
    sh = """#!/bin/bash
set -euo pipefail
git clean -nd
cmake -B /mnt/raid0/llm/llama.cpp-experimental/build-hip
python3 scripts/handoffs/index_state.py --check | tail -1
"""
    assert lint.scan_shell_text(sh, "ok_git.sh", {"HYG003"}) == []

    sh_pipestatus = """#!/bin/bash
git push origin HEAD | tee push.log
rc=${PIPESTATUS[0]}
"""
    assert lint.scan_shell_text(sh_pipestatus, "ok_ps.sh", {"HYG003"}) == []


# ---------------------------------------------------------------------------
# HYG004: unsafe-sed-or-glob-rm
# ---------------------------------------------------------------------------

def test_hyg004_flags_unchecked_sed_and_glob_rm() -> None:
    sh = """#!/bin/bash
sed -i "${L}a new line" handoffs/active/test.md
sed -i "$Nd" notes.txt
rm -rf receipt-ab/paired-*
rm -rf /mnt/raid0/llm/worktrees/stale-?
"""
    findings = lint.scan_shell_text(sh, "bad_sed_rm.sh", {"HYG004"})
    assert len(findings) == 4
    assert all(f.rule == "HYG004" for f in findings)

    py = """import subprocess
subprocess.run(["rm", "-rf", "artifacts/run-*"])
"""
    py_findings = lint.scan_python_text(py, "bad_rm.py", {"HYG004"})
    assert len(py_findings) == 1


def test_hyg004_allows_guarded_sed_and_exact_rm() -> None:
    sh = """#!/bin/bash
sed -i "${L:?missing line number}a new line" notes.md
sed -i 's/old/new/g' notes.md
rm -rf "$OWNED_WORK_DIR"
rm -f logs/*.bak
"""
    assert lint.scan_shell_text(sh, "ok_sed_rm.sh", {"HYG004"}) == []


# ---------------------------------------------------------------------------
# HYG005: ephemeral-tmp-or-quarantined-vidya-tag
# ---------------------------------------------------------------------------

def test_hyg005_flags_ephemeral_tmp_and_vidya_tags_in_durable_files() -> None:
    bad_md = (
        "# Report\n"
        f"- Artifact: `{_EPHEMERAL_DIR}/ephemeral_result.json`\n"
        f"- Link: file://{_EPHEMERAL_DIR}/trace.log\n"
        f"- Verified: done {_BELIEF_PREFIX} clm_123]\n"
        f"- Skipped: {_NO_BELIEF_PREFIX} tooling-repair]\n"
    )
    findings = lint.scan_durable_text(bad_md, "report.md", {"HYG005"})
    assert len(findings) == 4
    assert all(f.rule == "HYG005" for f in findings)

    bad_json = json.dumps({"output_path": f"{_EPHEMERAL_DIR}/run_out.json", "tag": f"{_BELIEF_PREFIX} cc]"})
    json_findings = lint.scan_durable_text(bad_json, "receipt.json", {"HYG005"})
    assert len(json_findings) == 2


def test_hyg005_allows_raid0_scratch_and_commit_provenance() -> None:
    good_md = (
        "# Report\n"
        "- Durable receipt: `data/c26-campaign-20261130/RECEIPT.json`\n"
        "- Scratch provenance: `/mnt/raid0/llm/tmp/c26-run/RESULT.json`\n"
        "- Provenance: commit `d7f43f17b`, protocol `E22-cpu-membw-ddr5-5600-20261129`\n"
    )
    assert lint.scan_durable_text(good_md, "report.md", {"HYG005"}) == []

    good_py = f'''"""Docstring explaining {_BELIEF_PREFIX} tag] is quarantined."""
import logging
logging.info("never emit {_NO_BELIEF_PREFIX} x]")
'''
    assert lint.scan_python_text(good_py, "clean.py", {"HYG005"}) == []


# ---------------------------------------------------------------------------
# Suppression & CLI behavior
# ---------------------------------------------------------------------------

def test_inline_suppression_and_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    suppressed = tmp_path / "suppressed.sh"
    suppressed.write_text(
        "#!/bin/bash\npkill -f foo # lint-ok: HYG001\n",
        encoding="utf-8",
    )
    assert lint.main([str(suppressed)]) == 0

    suppressed_md = tmp_path / "suppressed.md"
    suppressed_md.write_text(
        f"path: {_EPHEMERAL_DIR}/x.json <!-- lint-ok: HYG005 -->\n",
        encoding="utf-8",
    )
    assert lint.main([str(suppressed_md)]) == 0

    bad = tmp_path / "bad.sh"
    bad.write_text("#!/bin/bash\npkill -f llama-server\n", encoding="utf-8")

    rc_fail = lint.main(["--json", str(bad)])
    out_fail = json.loads(capsys.readouterr().out)
    assert rc_fail == 1
    assert out_fail["finding_count"] == 1
    assert out_fail["findings"][0]["rule"] == "HYG001"
    assert "fix" in out_fail["findings"][0]

    rc_warn = lint.main(["--warn-only", str(bad)])
    assert rc_warn == 0
    _ = capsys.readouterr()

    rc_list = lint.main(["--list-rules"])
    rules_out = json.loads(capsys.readouterr().out)
    assert rc_list == 0
    assert set(rules_out.keys()) == set(lint.ALL_RULES)

    assert lint.main(["--rule", "BOGUS", str(bad)]) == 2
    assert lint.main([str(tmp_path / "missing.sh")]) == 2


# ---------------------------------------------------------------------------
# Real corpus smoke checks (clean repo scripts, docs, and checklist gate)
# ---------------------------------------------------------------------------

def test_corpus_smoke_clean_repo_targets_and_checklist() -> None:
    checklist = REPO_ROOT / "docs" / "guides" / "e22-mi210-experiment-hygiene-checklist.md"
    assert checklist.is_file()
    checklist_lines = checklist.read_text(encoding="utf-8").splitlines()
    assert len(checklist_lines) < 80

    # Verify excluded Zen 2 / GeForce inversions are explicitly documented
    checklist_text = "\n".join(checklist_lines)
    for inv in ("MS-03", "MS-17", "MS-04", "MS-14", "PL-07", "PF-07"):
        assert inv in checklist_text
    assert "E22-cpu-membw-ddr5-5600-20261129" in checklist_text
    assert "gfx90a" in checklist_text
    assert _EPHEMERAL_DIR + "/" not in checklist_text

    # Smoke scan clean production scripts, guides, and C26 campaign receipts
    clean_targets = [
        REPO_ROOT / "scripts" / "checks" / "hygiene_prose_to_lint.py",
        REPO_ROOT / "scripts" / "validate",
        REPO_ROOT / "scripts" / "utils",
        REPO_ROOT / "docs" / "guides",
        REPO_ROOT / "data" / "c26-campaign-20261130",
    ]
    scanned, findings = lint.scan_paths(clean_targets, include_tests=False)
    assert len(scanned) >= 200
    assert findings == []

    # Verify legacy corpus detects real historical violations deterministically
    legacy_script = REPO_ROOT / "scripts" / "legacy" / "llm_cleanup.sh"
    if legacy_script.is_file():
        legacy_findings = lint.scan_file(legacy_script)
        assert any(f.rule == "HYG001" for f in legacy_findings)
