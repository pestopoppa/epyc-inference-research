"""Unit tests for AK-lineage-S2 EvoReplay 1773db16 line-level cycling & edit-taxonomy audit."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sqlite3
import subprocess

import pytest

from autokernel.history_replay import ak_lineage_s2_code_cohort as s2


def _make_edit(
    aid: str,
    iteration: int,
    diff_text: str,
    *,
    status: str = "measured_null",
    statement: str = "Vectorize Q4_K dot product with float4 loads.",
    mechanism_id: str = "akm-test",
    recorded_at: str | None = None,
    patch_key: str | None = None,
) -> s2.CodeEdit:
    return s2.CodeEdit(
        store="test-store/experiments.db",
        attempt_id=aid,
        iteration_found=iteration,
        recorded_at=recorded_at or f"2026-10-01T00:00:{iteration:02d}Z",
        campaign_id="camp-test",
        mechanism_id=mechanism_id,
        target_surface="ggml/src/test.cpp",
        target_symbol="test_fn",
        statement=statement,
        status=status,
        effect_fraction=0.02 if status == "kept" else 0.0,
        binding_source="retained_patch",
        patch_key=patch_key or f"patch:{hashlib.sha256(diff_text.encode()).hexdigest()}",
        diff_text=diff_text,
        edit_label=s2.led.classify(statement),
    )


def _solution_diff(parent: str, child: str) -> str:
    import difflib

    return "\n".join(
        difflib.unified_diff(parent.splitlines(), child.splitlines(), n=0)
    )


def test_evoreplay_1773db16_upstream_parity_fixture():
    """Exact parity with artifacts/autokernel/lineage-parity-20261101/upstream-check.py: (4, 1)."""
    sol_a = "alpha();\n123;\nfoo\nlong_base();"
    sol_b = "long_base();"
    sol_c = "long_base();\nalpha();\nalpha();\nalpha();\n123;\nfoo\nnew_line();"

    edits = [
        _make_edit("b", 1, _solution_diff(sol_a, sol_b)),
        _make_edit("c", 2, _solution_diff(sol_a, sol_c)),
    ]
    res = s2.detect_line_cycling(edits)
    # c adds: alpha() x3, foo (3-char nontrivial), new_line() -> 5 raw lines?
    # Wait: difflib against sol_a removes nothing for foo/123? No:
    # sol_a -> sol_c removes alpha(), 123;, foo and adds alpha() x3, 123;, foo, new_line():
    # wait: check what difflib outputs for sol_a -> sol_c vs upstream-check.py!
    # In upstream-check.py:
    #   a: "alpha();\n123;\nfoo\nlong_base();"
    #   b (parent=a): "long_base();"  -> removes alpha(), foo (123; filtered)
    #   c (parent=a): "long_base();\nalpha();\nalpha();\nalpha();\n123;\nfoo\nnew_line();"
    #     -> difflib matches long_base(), removes alpha(), 123;, foo, adds alpha()x3, foo, new_line() = 5?
    # Let's check exact parity with root lineage_diagnostics._diff!
    rem_c, add_c = s2.diff_from_solutions(sol_a, sol_c)
    # difflib(n=0) on ["alpha();","123;","foo","long_base();"] vs
    # ["long_base();","alpha();","alpha();","alpha();","123;","foo","new_line();"]:
    # matches ["alpha();","123;","foo"] and inserts "long_base();" before + "alpha();","alpha();","new_line();" after!
    assert add_c == ["long_base();", "alpha();", "alpha();", "new_line();"]
    assert rem_c == ["long_base();"]
    assert res["added_lines"] == 4
    assert res["recycled_added_lines"] == 1
    assert res["cycling_rate"] == 0.25


def test_evoreplay_cross_branch_same_iteration_short_line_and_numeric_filter():
    """Exact parity with tests/test_autokernel_lineage_diagnostics.py cross-branch test."""
    sol_a = "alpha();\nbase();"
    sol_root2 = "base();"
    sol_b = "base();"
    sol_same = "base();\nalpha();"
    sol_c = "base();\nalpha();\nalpha();\nalpha();\nfoo\n123;"

    edits = [
        _make_edit("b", 1, _solution_diff(sol_a, sol_b)),
        _make_edit("same", 1, _solution_diff(sol_root2, sol_same)),
        _make_edit("c", 2, _solution_diff(sol_a, sol_c)),
    ]
    res = s2.detect_line_cycling(edits)
    assert res["added_lines"] == 5
    assert res["recycled_added_lines"] == 1
    assert res["cycling_rate"] == 0.2
    assert res["per_edit_recycled_counts"]["same"] == 0
    assert res["per_edit_recycled_counts"]["c"] == 1


def test_binary_patch_hunk_ignored_and_comment_collapse():
    diff_text = "\n".join(
        [
            "diff --git a/bin.dat b/bin.dat",
            "GIT binary patch",
            "literal 12",
            "+not_code_binary_payload_line();",
            "-removed_binary_payload_line();",
            "diff --git a/ggml/src/k.cpp b/ggml/src/k.cpp",
            "index 1111111111111111111111111111111111111111..2222222222222222222222222222222222222222 100644",
            "--- a/ggml/src/k.cpp",
            "+++ b/ggml/src/k.cpp",
            "@@ -1,3 +1,4 @@",
            "-int old_var = 4; // trailing comment",
            "+int new_var = 8; /* inline comment */",
            "+#include <immintrin.h>",
            "+12345;",
            "+{",
        ]
    )
    rem, add = s2.parse_unified_diff(diff_text, collapse_numbers=False)
    assert rem == ["int old_var = 4;"]
    assert add == ["int new_var = 8;"]

    rem_c, add_c = s2.parse_unified_diff(diff_text, collapse_numbers=True)
    assert rem_c == ["int old_var = #;"]
    assert add_c == ["int new_var = #;"]


def test_wilson_ci_and_taxonomy_yield_table():
    lo0, hi0 = s2.wilson_ci(0, 10)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.35
    lo1, hi1 = s2.wilson_ci(10, 10)
    assert 0.65 < lo1 < 1.0 and hi1 == 1.0
    assert s2.wilson_ci(0, 0) == (None, None)

    records = [
        {
            "attempt_id": "a1",
            "status": "kept",
            "statement": "Vectorize loop with float4 packed loads.",
            "effect_fraction": 0.05,
            "edit_label": s2.led.classify("Vectorize loop with float4 packed loads."),
        },
        {
            "attempt_id": "a2",
            "status": "measured_null",
            "statement": "Vectorize loop with cache prefetch.",
            "effect_fraction": 0.001,
            "edit_label": s2.led.classify("Vectorize loop with cache prefetch."),
        },
        {
            "attempt_id": "a3",
            "status": "patch_rejected",
            "statement": "Fix overflow bug in mask check.",
            "effect_fraction": None,
            "edit_label": s2.led.classify("Fix overflow bug in mask check."),
        },
        {
            "attempt_id": "a4",
            "status": "lane_error",
            "statement": "",
            "effect_fraction": None,
            "edit_label": s2.led.classify(""),
        },
        {
            "attempt_id": "a5",
            "status": "measured_null",
            "statement": "Plain statement with no matching tokens.",
            "effect_fraction": -0.01,
            "edit_label": s2.led.classify("Plain statement with no matching tokens."),
        },
    ]
    table = s2.compute_taxonomy_table(records, recycled_edit_ids={"a2"})
    assert table["n_total"] == 5
    assert table["kept_total"] == 1
    assert set(table["by_label"]) == set(s2.LABELS) | {"unlabeled"}
    eff = table["by_label"]["efficiency"]
    assert eff["frequency"] == 2
    assert eff["kept"] == 1
    assert eff["yield_rate"] == 0.5
    assert eff["yield_over_frequency"] == 2.5
    assert eff["edits_with_recycled_lines"] == 1
    lo, hi = eff["wilson_95_ci"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0
    assert math.isclose(eff["mean_effect_fraction"], 0.0255, rel_tol=1e-4)
    assert table["unlabeled_breakdown"] == {
        "total": 2,
        "statement_missing": 1,
        "no_rule_match": 1,
    }


def test_receipt_hygiene_rejects_tmp_and_large_ints():
    s2.assert_receipt_hygiene({"ok": True, "count": 42, "path": "/mnt/raid0/llm/autokernel"})
    with pytest.raises(ValueError, match="/tmp/"):
        s2.assert_receipt_hygiene({"bad_path": "/tmp/scratch.json"})
    with pytest.raises(ValueError, match="raw int"):
        s2.assert_receipt_hygiene({"epoch_ms": 1_790_000_000_000})


def _init_experiments_db(db_path: Path, rows: list[tuple]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE experiments (
            attempt_id TEXT PRIMARY KEY,
            recorded_at TEXT,
            campaign_id TEXT,
            deployment TEXT,
            epoch_sha256 TEXT,
            hypothesis_id TEXT,
            mechanism_id TEXT,
            target_surface TEXT,
            target_symbol TEXT,
            statement TEXT,
            falsifier TEXT,
            status TEXT,
            effect_fraction REAL,
            exact_effect REAL,
            target_effect REAL,
            refusal_reason TEXT,
            result_sha256 TEXT,
            payload TEXT
        )
        """
    )
    con.executemany(
        "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()
    con.close()


def test_end_to_end_cryptographic_binding_git_commit_and_unkeyed_exclusion(tmp_path: Path):
    """Verify full-index <-> abbrev candidate_diff_sha256 match, git commit binding,
    duplicate patch dedup, runtime/bundled exclusion, and honest unkeyed rejection."""
    # 1. Create miniature git repo for champion_head commit resolution
    repo = tmp_path / "llama_repo"
    repo.mkdir()
    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/bin:/bin",
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init")
    src = repo / "kernel.cpp"
    src.write_text("int compute() {\n    int removed_line_xyz = 1;\n    return removed_line_xyz;\n}\n")
    git("add", "kernel.cpp")
    git("commit", "-m", "base")
    base_sha = git("rev-parse", "HEAD")

    src.write_text("int compute() {\n    int fast_path_val = 2;\n    return fast_path_val;\n}\n")
    git("add", "kernel.cpp")
    git("commit", "-m", "keep1")
    keep_sha = git("rev-parse", "HEAD")

    # 2. Build SHA-keyed store with:
    #    - Row 1 (kept, bound via champion_head AND cross-checked against candidate_diff_sha256)
    #    - Row 2 (measured_null, bound via candidate_diff_sha256 matching 9-char abbrev index, recycles removed_line_xyz!)
    #    - Row 3 (gate_refused, duplicate dispatch of Row 2's patch bytes)
    #    - Row 4 (runtime_pair non-code arm)
    #    - Row 5 (bundled_keeps serving gate)
    #    - Row 6 (abstained pre-authoring)
    #    - Row 7 (superseded patch_round=1 missing patch)
    stores_root = tmp_path / "autokernel"
    sha_store = stores_root / "campaigns" / "demo" / "store"
    pdir = sha_store / "patches"
    pdir.mkdir(parents=True)

    full_patch_1 = subprocess.run(
        ["git", "-C", str(repo), "diff", "--full-index", base_sha, keep_sha],
        capture_output=True,
        check=True,
    ).stdout
    abbrev_patch_1 = subprocess.run(
        ["git", "-C", str(repo), "diff", "--abbrev=9", base_sha, keep_sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    csha_1 = hashlib.sha256(s2.normalized_diff(abbrev_patch_1).encode()).hexdigest()
    dig_1 = hashlib.sha256(base_sha.encode() + b"\n" + full_patch_1).hexdigest()
    (pdir / f"akm-fast.lane0.{dig_1}.patch").write_bytes(full_patch_1)

    patch_2_text = "\n".join(
        [
            "diff --git a/kernel.cpp b/kernel.cpp",
            "index aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa..bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb 100644",
            "--- a/kernel.cpp",
            "+++ b/kernel.cpp",
            "@@ -1,4 +1,4 @@",
            " int compute() {",
            "-    int fast_path_val = 2;",
            "+    int removed_line_xyz = 1;",
            "     return fast_path_val;",
            " }",
        ]
    ) + "\n"
    patch_2_bytes = patch_2_text.encode()
    patch_2_abbrev9 = patch_2_text.replace(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa..bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "aaaaaaaaa..bbbbbbbbb",
    )
    csha_2 = hashlib.sha256(s2.normalized_diff(patch_2_abbrev9).encode()).hexdigest()
    dig_2 = hashlib.sha256(keep_sha.encode() + b"\n" + patch_2_bytes).hexdigest()
    (pdir / f"akm-recycle.lane0.{dig_2}.patch").write_bytes(patch_2_bytes)

    def make_row(aid, ts, mech, stmt, status, eff, payload_dict):
        return (
            aid, ts, "demo", "dep", "e0", "h0", mech, "kernel.cpp", "compute",
            stmt, "falsifier", status, eff, None, None, None, None, json.dumps(payload_dict),
        )

    sha_rows = [
        make_row(
            "att-1", "2026-10-01T00:00:01Z", "akm-fast",
            "Vectorize loop with float4 packed loads.", "kept", 0.05,
            {"champion_head": keep_sha, "candidate_diff_sha256": csha_1, "patch_round": 1},
        ),
        make_row(
            "att-2", "2026-10-01T00:00:02Z", "akm-recycle",
            "Restore old scalar path to fix bug.", "gate_refused", None,
            {"candidate_diff_sha256": csha_2, "patch_round": 1},
        ),
        make_row(
            "att-3", "2026-10-01T00:00:03Z", "akm-recycle",
            "Restore old scalar path to fix bug.", "measured_null", -0.01,
            {"candidate_diff_sha256": csha_2, "patch_round": 1},
        ),
        make_row(
            "att-4", "2026-10-01T00:00:04Z", "runtime-arm-threads",
            "Declared runtime arm threads=48.", "kept", 0.03,
            {"runtime_pair": True},
        ),
        make_row(
            "att-5", "2026-10-01T00:00:05Z", "serving-gate-1",
            None, "measured_serving_gate", 0.04,
            {"bundled_keeps": True, "at_commit": keep_sha},
        ),
        make_row(
            "att-6", "2026-10-01T00:00:06Z", None,
            None, "abstained", None,
            {"patch_round": 0},
        ),
        make_row(
            "att-7", "2026-10-01T00:00:07Z", "akm-superseded",
            "Fuse epilogue into kernel.", "superseded", None,
            {"patch_round": 1},
        ),
    ]
    _init_experiments_db(sha_store / "experiments.db", sha_rows)

    # 3. Build legacy unkeyed store (`loop-memory` pattern):
    #    - 1 kept row with git commit
    #    - 1 measured_null row with ONLY unkeyed overwritable `.patch` on disk (MUST NOT bind!)
    legacy_store = stores_root / "loop-memory"
    (legacy_store / "patches").mkdir(parents=True)
    (legacy_store / "patches" / "akm-old.lane0.patch").write_bytes(patch_2_bytes)
    legacy_rows = [
        make_row(
            "leg-1", "2026-09-01T00:00:01Z", "akm-fast",
            "Vectorize loop with float4 packed loads.", "kept", 0.05,
            {"champion_head": keep_sha},
        ),
        make_row(
            "leg-2", "2026-09-01T00:00:02Z", "akm-old",
            "Prune redundant mask check.", "measured_null", 0.0,
            {},
        ),
    ]
    _init_experiments_db(legacy_store / "experiments.db", legacy_rows)

    report = s2.run_analysis(stores_root=stores_root, llama_repo=repo)
    s2.assert_receipt_hygiene(report)

    cov = report["coverage_summary"]
    assert cov["stores_scanned"] == 2
    assert cov["total_db_rows"] == 9
    assert cov["authoring_bound_code_rows"] == 4  # att-1, att-2, att-3, leg-1
    assert cov["authoring_bound_unique_patches"] == 3  # att-1, dedup(att-2,att-3), leg-1
    assert cov["missing_patch_unkeyed_historical"] == 1  # leg-2
    assert cov["missing_patch_sha_store_unretained"] == 1  # att-7
    assert cov["missing_patch_count"] == 2
    assert cov["runtime_config_arms_non_code"] == 1  # att-4
    assert cov["bundled_serving_gates_non_authoring"] == 1  # att-5
    assert cov["pre_authoring_or_infra"] == 1  # att-6
    assert cov["kept_commit_vs_patch_checked"] == 1
    assert cov["kept_commit_vs_patch_exact_matches"] == 1
    # Exact partition conservation
    assert (
        cov["authoring_bound_code_rows"]
        + cov["missing_patch_count"]
        + cov["authoring_failed_no_diff"]
        + cov["runtime_config_arms_non_code"]
        + cov["bundled_serving_gates_non_authoring"]
        + cov["pre_authoring_or_infra"]
        == cov["total_db_rows"]
    )

    # Verify line-level cycling caught `int removed_line_xyz = 1;` re-added after att-1 removed it!
    sha_cyc = report["line_level_cycling_pooled"]["sha_keyed_unbiased_unique_patches"]
    assert sha_cyc["edit_count"] == 2
    assert sha_cyc["recycled_added_lines"] == 1
    assert sha_cyc["decomposition"]["from_kept_removal"] == 1

    # Verify unbiased SHA-keyed taxonomy excludes leg-1 (survivorship-biased) and att-4 (runtime)
    tax = report["edit_taxonomy_yield_vs_frequency"]["primary_unbiased_sha_keyed_all_rows"]
    assert tax["n_total"] == 3
    assert tax["kept_total"] == 1
    assert tax["by_label"]["efficiency"]["kept"] == 1
    assert tax["by_label"]["bug_fix"]["frequency"] == 2
    assert tax["by_label"]["bug_fix"]["kept"] == 0
    # Dedup promotes att-2 (gate_refused) -> att-3 (measured_null)
    tax_ded = report["edit_taxonomy_yield_vs_frequency"][
        "sensitivity_unbiased_sha_keyed_unique_patches"
    ]
    assert tax_ded["n_total"] == 2
    assert tax_ded["by_label"]["bug_fix"]["frequency"] == 1
    assert tax_ded["by_label"]["bug_fix"]["measured"] == 1


def test_stable_tie_handling_same_iteration():
    """Edits sharing `iteration_found` never cycle into one another and sort deterministically."""
    d_rem = _solution_diff("int shared_var = 1;\nint base_x = 0;", "int base_x = 0;")
    d_add = _solution_diff("int base_x = 0;", "int base_x = 0;\nint shared_var = 1;")
    d_later = _solution_diff("int base_x = 0;", "int base_x = 0;\nint shared_var = 1;")

    e1 = _make_edit("tie-a", 1, d_rem, recorded_at="2026-10-01T00:00:01Z")
    e2 = _make_edit("tie-b", 1, d_add, recorded_at="2026-10-01T00:00:01Z")
    e3 = _make_edit("after", 2, d_later, recorded_at="2026-10-01T00:00:02Z")

    r_fwd = s2.detect_line_cycling([e1, e2, e3])
    r_rev = s2.detect_line_cycling([e3, e2, e1])
    assert r_fwd["recycled_added_lines"] == 1
    assert r_fwd["per_edit_recycled_counts"] == {"tie-a": 0, "tie-b": 0, "after": 1}
    assert r_fwd["recycled_added_lines"] == r_rev["recycled_added_lines"]
    assert r_fwd["added_lines"] == r_rev["added_lines"]
    assert r_fwd["sample_events"] == r_rev["sample_events"]


def test_exact_parity_with_root_lineage_diagnostics_if_present():
    """Cross-verify exact numerical agreement against root scripts/autokernel/lineage_diagnostics.py."""
    import importlib.util

    root_mod_path = Path("/workspace/scripts/autokernel/lineage_diagnostics.py")
    if not root_mod_path.is_file():
        pytest.skip("root lineage_diagnostics.py not present")
    spec = importlib.util.spec_from_file_location("_root_lineage_diag", root_mod_path)
    assert spec is not None and spec.loader is not None
    root_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root_mod)

    sols = {
        "r0": "int alpha_line = 1;\nint beta_line = 2;\n123;\nfoo\nint keep_base = 0;",
        "r1": "int beta_line = 2;\nint keep_base = 0;",
        "r2": "int alpha_line = 1;\nint keep_base = 0;\nint gamma_line = 3;",
        "r3": "int alpha_line = 1;\nint beta_line = 2;\nint alpha_line = 1;\nfoo\n456;\nint keep_base = 0;",
    }
    root_rows = [
        {"id": "r0", "iteration_found": 0, "parent_id": None, "solution": sols["r0"],
         "metrics": {}, "edit_labels": [], "edit_label_source": {"annotator": "t", "rubric_revision": "1773db16"}},
        {"id": "r1", "iteration_found": 1, "parent_id": "r0", "solution": sols["r1"],
         "metrics": {}, "edit_labels": [], "edit_label_source": {"annotator": "t", "rubric_revision": "1773db16"}},
        {"id": "r2", "iteration_found": 2, "parent_id": "r0", "solution": sols["r2"],
         "metrics": {}, "edit_labels": [], "edit_label_source": {"annotator": "t", "rubric_revision": "1773db16"}},
        {"id": "r3", "iteration_found": 3, "parent_id": "r2", "solution": sols["r3"],
         "metrics": {}, "edit_labels": [], "edit_label_source": {"annotator": "t", "rubric_revision": "1773db16"}},
    ]
    root_res = root_mod.analyze(root_rows, direction="higher_better")["cycling"]
    s2_edits = [
        _make_edit("r1", 1, _solution_diff(sols["r0"], sols["r1"])),
        _make_edit("r2", 2, _solution_diff(sols["r0"], sols["r2"])),
        _make_edit("r3", 3, _solution_diff(sols["r2"], sols["r3"])),
    ]
    s2_res = s2.detect_line_cycling(s2_edits)
    assert s2_res["added_lines"] == root_res["added_lines"]
    assert s2_res["recycled_added_lines"] == root_res["recycled_added_lines"]
    assert s2_res["cycling_rate"] == round(root_res["rate"], 6)

