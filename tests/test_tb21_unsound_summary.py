from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_BENCHMARK_DIR = REPO_ROOT / "scripts" / "benchmark"
if str(SCRIPTS_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_BENCHMARK_DIR))

from tb_summary import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    TBRunResultsError,
    UnsoundRegistryError,
    format_tb_summary,
    load_unsound_registry,
    main,
    parse_tb_results,
    summarize_tb_run,
)

EXPECTED_UPSTREAM_ISSUE = {
    "build-cython-ext": "https://github.com/harbor-framework/terminal-bench-2-1/issues/240",
    "qemu-startup": "https://github.com/harbor-framework/terminal-bench-2-1/issues/233",
    "qemu-alpine-ssh": "https://github.com/harbor-framework/terminal-bench-2-1/issues/233",
    "protein-assembly": "https://github.com/harbor-framework/terminal-bench-2-1/pull/247",
}

EXPECTED_NANOEVAL_REPORTED = {
    "mcmc-sampling-stan": "https://github.com/harbor-framework/terminal-bench-2/issues/74",
    "torch-tensor-parallelism": "https://github.com/pytorch/pytorch/pull/154976",
    "crack-7z-hash": "https://github.com/harbor-framework/terminal-bench-2/pull/28",
}


def test_registry_schema_completeness():
    registry = load_unsound_registry(DEFAULT_REGISTRY_PATH)
    assert len(registry) == 7

    upstream = {k: v for k, v in registry.items() if v.category == "upstream_issue"}
    nanoeval = {k: v for k, v in registry.items() if v.category == "nanoeval_reported"}

    assert set(upstream.keys()) == set(EXPECTED_UPSTREAM_ISSUE.keys())
    assert set(nanoeval.keys()) == set(EXPECTED_NANOEVAL_REPORTED.keys())

    for task, url in EXPECTED_UPSTREAM_ISSUE.items():
        entry = upstream[task]
        assert entry.upstream_url == url
        assert entry.provenance == "intake-2791"
        assert entry.task_checksum.startswith("sha256:")
        assert entry.summary

    for task, url in EXPECTED_NANOEVAL_REPORTED.items():
        entry = nanoeval[task]
        assert entry.upstream_url == url
        assert entry.provenance == "intake-2791"
        assert entry.task_checksum.startswith("sha256:")
        assert entry.summary


def test_sound_subset_and_strict_sound_subset_rates():
    registry = load_unsound_registry(DEFAULT_REGISTRY_PATH)
    # 10 total non-errored tasks + 1 errored task:
    # - 3 sound tasks passed
    # - 1 sound task failed
    # - 4 upstream_issue tasks: 3 failed, 1 passed (protein-assembly)
    # - 2 nanoeval_reported tasks: 1 failed (crack-7z-hash), 1 passed (mcmc-sampling-stan)
    # - 1 errored sound task (excluded from denominators per typed outcomes)
    raw = {
        "results": [
            {"task": "sound-a", "outcome": "passed"},
            {"task": "sound-b", "outcome": "passed"},
            {"task": "sound-c", "outcome": "passed"},
            {"task": "sound-d", "outcome": "failed"},
            {"task": "sound-err", "outcome": "errored"},
            {"task": "build-cython-ext", "outcome": "failed"},
            {"task": "qemu-startup", "outcome": "failed"},
            {"task": "qemu-alpine-ssh", "outcome": "failed"},
            {"task": "protein-assembly", "outcome": "passed"},
            {"task": "crack-7z-hash", "outcome": "failed"},
            {"task": "mcmc-sampling-stan", "outcome": "passed"},
        ]
    }
    parsed = parse_tb_results(raw)
    summary = summarize_tb_run(parsed, registry)

    # Full: 5 passed / 10 non-errored = 0.5
    assert summary.total_records == 11
    assert summary.passed == 5
    assert summary.failed == 5
    assert summary.errored == 1
    assert summary.full_denominator == 10
    assert summary.full_rate == pytest.approx(0.5)

    # Sound subset (excluding 4 upstream_issue): 4 passed / 6 non-errored = 0.666667
    assert summary.sound_denominator == 6
    assert summary.sound_passed == 4
    assert summary.sound_failed == 2
    assert summary.sound_subset_rate == pytest.approx(4 / 6, abs=1e-6)

    # Strict sound subset (excluding 4 upstream_issue + 2 nanoeval_reported): 3 passed / 4 = 0.75
    assert summary.strict_sound_denominator == 4
    assert summary.strict_sound_passed == 3
    assert summary.strict_sound_failed == 1
    assert summary.strict_sound_subset_rate == pytest.approx(0.75)

    assert [x.task for x in summary.upstream_unsound_in_run] == [
        "build-cython-ext",
        "protein-assembly",
        "qemu-alpine-ssh",
        "qemu-startup",
    ]
    assert [x.task for x in summary.nanoeval_reported_in_run] == [
        "crack-7z-hash",
        "mcmc-sampling-stan",
    ]


def test_cli_prints_full_and_sound_subset_rates_side_by_side(tmp_path: Path, capsys):
    results_path = tmp_path / "tb_results.json"
    results_path.write_text(
        json.dumps(
            {
                "sound-1": True,
                "sound-2": False,
                "build-cython-ext": False,
                "torch-tensor-parallelism": False,
            }
        ),
        encoding="utf-8",
    )

    rc = main([str(results_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "full_rate: 25.00% (1/4)" in out
    assert "sound_subset_rate: 33.33% (1/3)" in out
    assert "strict_sound_subset_rate: 50.00% (1/2)" in out
    assert "build-cython-ext" in out
    assert EXPECTED_UPSTREAM_ISSUE["build-cython-ext"] in out
    assert "torch-tensor-parallelism" in out
    assert EXPECTED_NANOEVAL_REPORTED["torch-tensor-parallelism"] in out

    rc_json = main([str(results_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["full_rate"] == pytest.approx(0.25)
    assert payload["sound_subset_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert payload["strict_sound_subset_rate"] == pytest.approx(0.5)


def test_formatted_summary_handles_no_unsound_tasks():
    registry = load_unsound_registry(DEFAULT_REGISTRY_PATH)
    summary = summarize_tb_run([("clean-1", "passed"), ("clean-2", "passed")], registry)
    text = format_tb_summary(summary)
    assert "full_rate: 100.00% (2/2) | sound_subset_rate: 100.00% (2/2)" in text
    assert "Flagged upstream_issue tasks in run: none" in text
    assert "Flagged nanoeval_reported tasks in run: none" in text


def test_fail_closed_on_missing_or_malformed_registry(tmp_path: Path, capsys):
    missing_reg = tmp_path / "does_not_exist.yaml"
    with pytest.raises(UnsoundRegistryError, match="not found"):
        load_unsound_registry(missing_reg)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("tasks: [1, 2, 3\n", encoding="utf-8")
    with pytest.raises(UnsoundRegistryError, match="Malformed YAML"):
        load_unsound_registry(bad_yaml)

    missing_url = tmp_path / "missing_url.yaml"
    missing_url.write_text(
        yaml.safe_dump(
            {
                "tasks": [
                    {
                        "task": "build-cython-ext",
                        "category": "upstream_issue",
                        "provenance": "intake-2791",
                        "summary": "missing upstream_url",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UnsoundRegistryError, match="upstream_url"):
        load_unsound_registry(missing_url)

    bad_cat = tmp_path / "bad_cat.yaml"
    bad_cat.write_text(
        yaml.safe_dump(
            {
                "tasks": [
                    {
                        "task": "build-cython-ext",
                        "category": "unknown_bucket",
                        "upstream_url": "https://github.com/harbor-framework/terminal-bench-2-1/issues/240",
                        "provenance": "intake-2791",
                        "summary": "bad category",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UnsoundRegistryError, match="Invalid category"):
        load_unsound_registry(bad_cat)

    # CLI returns non-zero exit code on missing registry
    results_path = tmp_path / "ok.json"
    results_path.write_text(json.dumps([{"task": "a", "passed": True}]), encoding="utf-8")
    rc = main([str(results_path), "--registry", str(missing_reg)])
    assert rc == 2
    assert "ERROR:" in capsys.readouterr().err

    with pytest.raises(TBRunResultsError):
        parse_tb_results([])
