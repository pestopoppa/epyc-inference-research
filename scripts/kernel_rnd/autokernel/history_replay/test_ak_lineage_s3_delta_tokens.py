"""Unit tests for AK-lineage-S3 offline semantic-delta token measurement."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from . import ak_lineage_s3_delta_tokens as s3


def _make_store(db_path: Path, rows: list[tuple], *, include_spawn: bool = True) -> Path:
    con = sqlite3.connect(db_path)
    try:
        if include_spawn:
            con.execute(
                """
                CREATE TABLE experiments (
                    attempt_id TEXT,
                    recorded_at TEXT,
                    campaign_id TEXT,
                    epoch_sha256 TEXT,
                    mechanism_id TEXT,
                    target_surface TEXT,
                    target_symbol TEXT,
                    statement TEXT,
                    falsifier TEXT,
                    status TEXT,
                    effect_fraction REAL,
                    refusal_reason TEXT,
                    spawn_parent TEXT,
                    branch_id TEXT,
                    depth INTEGER
                )
                """
            )
            con.executemany(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
        else:
            con.execute(
                """
                CREATE TABLE experiments (
                    attempt_id TEXT,
                    recorded_at TEXT,
                    campaign_id TEXT,
                    epoch_sha256 TEXT,
                    mechanism_id TEXT,
                    target_surface TEXT,
                    target_symbol TEXT,
                    statement TEXT,
                    falsifier TEXT,
                    status TEXT,
                    effect_fraction REAL,
                    refusal_reason TEXT
                )
                """
            )
            con.executemany(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [r[:12] for r in rows],
            )
        con.commit()
    finally:
        con.close()
    return db_path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_lineage_reconstructs_retry_refinement_and_champion_edges():
    proposals = [
        s3.ProposalRow(
            attempt_id="aaaa11110000", recorded_at="2026-10-01T00:00:01Z",
            campaign_id="c1", epoch_sha256="ep1" * 10,
            mechanism_id="akm-q4k-scale", target_surface="iqk.cpp", target_symbol="dot_q4k",
            statement="Vectorize Q4_K scale unpack in dot_q4k using AVX512 shuffle with 4-way unroll.",
            falsifier="Reject if MUL_MAT fails or paired A/B does not clear noise floor.",
            status="hypothesis_rejected", effect_fraction=None,
            refusal_reason="Packus operates within 128-bit lanes and corrupts upper scale bytes.",
            spawn_parent="deadbeef1234", branch_id="lane0", depth=1,
        ),
        s3.ProposalRow(
            attempt_id="bbbb22220000", recorded_at="2026-10-01T00:01:01Z",
            campaign_id="c1", epoch_sha256="ep1" * 10,
            mechanism_id="akm-q4k-scale", target_surface="iqk.cpp", target_symbol="dot_q4k",
            statement="Vectorize Q4_K scale unpack in dot_q4k using AVX512 shuffle with 4-way unroll.",
            falsifier="Reject if MUL_MAT fails or paired A/B does not clear noise floor.",
            status="kept", effect_fraction=0.042,
            refusal_reason="",
            spawn_parent="deadbeef1234", branch_id="lane0", depth=1,
        ),
        s3.ProposalRow(
            attempt_id="cccc33330000", recorded_at="2026-10-01T00:02:01Z",
            campaign_id="c1", epoch_sha256="ep2" * 10,
            mechanism_id="akm-q4k-scale-v2", target_surface="iqk.cpp", target_symbol="dot_q4k",
            statement="Extend dot_q4k unpack to 8-way unroll and hoist q8_1 scale load outside k_block loop.",
            falsifier="Reject if MUL_MAT fails or paired A/B does not clear noise floor.",
            status="measured_null", effect_fraction=0.001,
            refusal_reason="Effect +0.1% inside noise floor.",
            spawn_parent="cafebabe5678", branch_id="lane0", depth=2,
        ),
        s3.ProposalRow(
            attempt_id="dddd44440000", recorded_at="2026-10-01T00:03:01Z",
            campaign_id="c1", epoch_sha256="ep2" * 10,
            mechanism_id="akm-solo-rows", target_surface="ggml-cpu.c", target_symbol="node_is_solo",
            statement="Raise ggml_cpu_tiny_solo_rows threshold from 1 to 5 for F32 solo ops.",
            falsifier="Reject if cpu_graph_sync fails.",
            status="regression", effect_fraction=-0.031,
            refusal_reason="Measured -3.1% regression.",
            spawn_parent="cafebabe5678", branch_id="lane1", depth=2,
        ),
    ]

    nodes = s3.build_lineage(proposals)
    assert [n.edge_type for n in nodes] == [
        "anchor_root",
        "same_mechanism_retry",
        "same_symbol_refinement",
        "champion_continuation",
    ]
    assert nodes[0].parent_ref == "anchor:deadbeef12"
    assert nodes[1].parent_ref == "aaaa111100"
    assert "retry of aaaa111100" in nodes[1].new_delta
    assert "same falsifier as aaaa111100" in nodes[1].hypothesis_delta
    assert nodes[1].qualitative_outcome == "Improved"
    assert nodes[2].parent_ref == "bbbb222200"
    assert nodes[2].qualitative_outcome == "Neutral (inside noise floor)"
    assert "q8_1" in nodes[2].new_delta
    assert nodes[3].parent_ref == "bbbb222200"
    assert nodes[3].qualitative_outcome == "Degraded"


def test_lossless_round_trip_and_tamper_detection():
    proposals = [
        s3.ProposalRow(
            attempt_id="11112222aa33", recorded_at="2026-10-01T00:00:01Z",
            campaign_id="c1", epoch_sha256="epochA",
            mechanism_id="akm-fuse-norm", target_surface="ggml-cpu.c", target_symbol="try_fuse",
            statement="Fuse RMS_NORM with F16 MUL_MAT for nrows <= 3 in try_fuse.",
            falsifier="Reject on cpu_graph_sync mismatch.",
            status="kept", effect_fraction=0.035, refusal_reason="",
            spawn_parent="abc123456789", branch_id="lane0", depth=1,
        ),
        s3.ProposalRow(
            attempt_id="44445555bb66", recorded_at="2026-10-01T00:01:01Z",
            campaign_id="c1", epoch_sha256="epochB",
            mechanism_id="akm-fuse-norm-5", target_surface="ggml-cpu.c", target_symbol="try_fuse",
            statement="Widen try_fuse RMS_NORM -> F16 MUL_MAT predicate to nrows <= 5 with split_k=4.",
            falsifier="Reject on cpu_graph_sync mismatch.",
            status="measured_null", effect_fraction=0.002, refusal_reason="Within noise floor.",
            spawn_parent="def987654321", branch_id="lane0", depth=2,
        ),
    ]
    nodes = s3.build_lineage(proposals)
    prior_nodes = list(reversed(nodes))
    prior_dicts = [n.row.as_prior_dict(current_epoch="epochB") for n in prior_nodes]

    rendered = s3.render_semantic_delta_context(
        prior_nodes, prior_dicts, current_epoch="epochB", limit=12
    )
    chk = s3.verify_lossless_round(rendered, prior_nodes, current_epoch="epochB")
    assert chk["lossless_fields"] is True
    assert chk["field_mismatches"] == 0
    assert chk["missing_markers"] == 0
    assert chk["invalid_qualitative"] == 0
    assert "epoch:same" in rendered
    assert "epoch:stale" in rendered

    # Stale epoch must never leak numeric effect in raw full context either.
    raw = s3.render_raw_full_proposal_context(
        prior_nodes, prior_dicts, current_epoch="epochB", limit=12
    )
    assert "+3.500%" not in raw

    # Dropping a required marker breaks the lossless check.
    tampered = rendered.replace("  HYPOTHESIS:", "  DROPPED:")
    bad_chk = s3.verify_lossless_round(tampered, prior_nodes, current_epoch="epochB")
    assert bad_chk["lossless_fields"] is False
    assert bad_chk["missing_markers"] >= 1


def test_token_counter_fallback_and_exact_qwen3_bpe():
    fb = s3.build_token_counter(None, allow_fallback=True)
    assert fb.exact is False
    assert fb.name == "fallback:char4-ceil"
    assert fb.count("abcdefgh") == 2

    with pytest.raises(FileNotFoundError):
        s3.build_token_counter(Path("/nonexistent/tokenizer.json"), allow_fallback=False)

    if s3.DEFAULT_TOKENIZER_JSON.is_file():
        exact = s3.build_token_counter(s3.DEFAULT_TOKENIZER_JSON, allow_fallback=False)
        assert exact.exact is True
        assert exact.vocab_size == 151643
        assert exact.count("FROM: anchor:abc -> TO: `akm-test`") > 0


def test_run_audit_adopt_vs_decline_and_readonly_store_immutability(tmp_path: Path):
    long_stmt = (
        "In ggml_cpu_try_fuse_ops fuse RMS_NORM and F16 MUL_MAT for contiguous unweighted inputs. "
        + ("Detailed architectural analysis of cache line alignment, thread partitioning, and memory traffic. " * 14)
    )
    long_fals = (
        "Reject if any cpu_graph_sync native suite fails, or if frozen-request greedy tokens diverge. "
        + ("Repeated boilerplate measurement protocol clause with calibration noise floor checks. " * 10)
    )
    long_ref = (
        "The stated predicate does not engage the fixture cases needed for validation. "
        + ("Extended verbose critic commentary repeating earlier stack trace and line context. " * 25)
    )
    verbose_rows = [
        (
            f"aid{i:07d}xx", f"2026-10-01T00:{i:02d}:00Z", "c-verbose", "ep1" * 10,
            f"akm-fuse-{i % 2}", "ggml/src/ggml-cpu/ggml-cpu.c", "ggml_cpu_try_fuse_ops",
            long_stmt + f" variant_k={i}", long_fals,
            "superseded" if i % 3 == 0 else "hypothesis_rejected",
            None, long_ref, "abc123456789", "lane0", i + 1,
        )
        for i in range(6)
    ]
    db_verbose = _make_store(tmp_path / "verbose.db", verbose_rows)
    before_sha = _sha256(db_verbose)

    fb = s3.build_token_counter(None)
    rep_adopt = s3.run_audit([db_verbose], fb, stores_root=tmp_path)
    assert _sha256(db_verbose) == before_sha  # strictly read-only
    assert rep_adopt["verdict"] == "ADOPT_DELTA_RENDERING"
    assert rep_adopt["aggregate"]["all_rounds_field_lossless"] is True
    assert rep_adopt["aggregate"]["reduction_vs_raw_full_pct"] >= 15.0
    assert rep_adopt["aggregate"]["reduction_vs_live_proposal_pct"] >= 15.0
    assert rep_adopt["aggregate"]["reduction_vs_live_full_context_pct"] > 0.0

    # Terse store where live actor_render is already shorter than structured delta -> DECLINE_WITH_NUMBER.
    terse_rows = [
        (
            f"tid{i:07d}xx", f"2026-10-01T00:{i:02d}:00Z", "c-terse", "ep1" * 10,
            f"akm-t{i}", "a.cu", "f",
            f"Change unroll to {i + 2}.", "",
            "measured_null", 0.001, "",
        )
        for i in range(5)
    ]
    db_terse = _make_store(tmp_path / "terse.db", terse_rows, include_spawn=False)
    db_empty = _make_store(tmp_path / "empty.db", terse_rows[:1], include_spawn=False)

    rep_decline = s3.run_audit([db_terse, db_empty], fb, stores_root=tmp_path)
    assert rep_decline["verdict"] == "DECLINE_WITH_NUMBER"
    assert len(rep_decline["stores_eligible"]) == 1
    assert len(rep_decline["stores_excluded"]) == 1
    assert rep_decline["aggregate"]["all_rounds_field_lossless"] is True

    # CLI round-trip test.
    out_json = tmp_path / "receipt.json"
    rc = s3.main([
        "--store", str(db_terse),
        "--tokenizer-json", str(tmp_path / "missing.json"),
        "--out", str(out_json),
    ])
    assert rc == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema"] == s3.SCHEMA
    assert loaded["task_id"] == "AK-lineage-S3"
    assert loaded["verdict"] == "DECLINE_WITH_NUMBER"


def test_split_live_actor_sections_keeps_governance_and_isolates_proposals():
    sample = (
        "## ALREADY IMPLEMENTED AT HEAD: do not re-propose\n"
        "- `akm-kept-1`\n\n"
        "## Formed but never measured — consider these FIRST\n"
        "- `akm-sup-1` — statement\n\n"
        "## DIMINISHING-RETURNS ESCAPE — mandatory for this turn\n"
        "- `local fusion`: 3 failures\n\n"
        "## Already tried\n"
        "- `akm-1` → measured_null —\n"
    )
    gov, prop = s3.split_live_actor_sections(sample)
    assert "ALREADY IMPLEMENTED AT HEAD" in gov
    assert "DIMINISHING-RETURNS ESCAPE" in gov
    assert "Already tried" not in gov
    assert "Formed but never measured" not in gov
    assert "Formed but never measured" in prop
    assert "Already tried" in prop
    assert "DIMINISHING-RETURNS ESCAPE" not in prop

