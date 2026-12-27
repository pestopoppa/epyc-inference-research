"""Pure-CPU tests for V141-HIP-VARSHAPE-VRAM-LEAK-AUDIT-1 (no GPU, no network)."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "scripts" / "benchmark" / "run_v141_hip_varshape_vram_audit.py"
REPORT = ROOT / "data" / "2026-12-27" / "V141-HIP-VARSHAPE-STATIC-AUDIT.json"
LLAMA = Path("/mnt/raid0/llm/llama.cpp")

_spec = importlib.util.spec_from_file_location("v141_harness", HARNESS)
h = importlib.util.module_from_spec(_spec)
sys.modules["v141_harness"] = h
_spec.loader.exec_module(h)

REQUIRED = {"file", "line", "symbol", "key_type", "eviction_or_bound", "leak_risk", "remediation"}
RISKS = {"none", "low", "medium", "high"}


# ------------------------------------------------------------------------------------------ static audit report
@pytest.fixture(scope="module")
def report():
    return json.loads(REPORT.read_text())


def test_report_schema(report):
    assert report["brief_id"] == "V141-HIP-VARSHAPE-VRAM-LEAK-AUDIT-1"
    assert report["llama_cpp_commit"].startswith("3be46ad2a")
    entries = report["entries"]
    assert len(entries) >= 15
    assert len({e["id"] for e in entries}) == len(entries)
    for e in entries:
        assert REQUIRED <= e.keys(), e.get("id")
        assert e["leak_risk"] in RISKS
        assert isinstance(e["line"], int) and e["line"] > 0
        assert e["file"].startswith(("ggml/src/ggml-cuda/", "src/", "tools/server/"))
        if e["leak_risk"] != "none":
            assert len(e["remediation"]) > 40, e["id"]


def test_report_covers_required_areas(report):
    cats = {e["category"] for e in report["entries"]}
    for c in ("scratch_pool", "hip_graph_cache", "mrope_cache", "per_ubatch_scratch", "server_slot_cache"):
        assert c in cats
    ids = {e["id"] for e in report["entries"]}
    for i in ("pool_vmm", "pool_leg", "cuda_graphs_map", "q8ip_q8pc_registry", "dflash_compact_vocab",
              "server_prompt_cache", "server_ctx_checkpoints"):
        assert i in ids
    worst = max(report["entries"], key=lambda e: ["none", "low", "medium", "high"].index(e["leak_risk"]))
    assert worst["leak_risk"] == report["summary"]["highest_risk"]


@pytest.mark.skipif(shutil.which("git") is None or not (LLAMA / ".git").exists(), reason="llama.cpp repo absent")
def test_report_entries_grounded_in_commit(report):
    """Every entry's file exists at 3be46ad2a and its symbol token appears within +-12 lines of the cited line."""
    import re

    cache: dict[str, list[str]] = {}
    for e in report["entries"]:
        if e["file"] not in cache:
            out = subprocess.run(["git", "-C", str(LLAMA), "show", f"3be46ad2a:{e['file']}"],
                                 capture_output=True, text=True, check=True).stdout
            cache[e["file"]] = out.splitlines()
        lines = cache[e["file"]]
        assert e["line"] <= len(lines), e["id"]
        window = "\n".join(lines[max(0, e["line"] - 13): e["line"] + 12])
        tokens = [t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", e["symbol"])]
        assert any(t in window for t in tokens), (e["id"], tokens)


# ---------------------------------------------------------------------------------------------------- schedule
def test_schedule_deterministic_and_seed_sensitive():
    a, b = h.build_schedule(141), h.build_schedule(141)
    assert a == b and h.schedule_digest(a) == h.schedule_digest(b)
    assert h.schedule_digest(h.build_schedule(142)) != h.schedule_digest(a)


def test_schedule_coverage_and_warmup_split():
    s = h.build_schedule()
    info = h.validate_schedule(s)
    assert info["ok"], info["errors"]
    assert info["n_requests"] == 200 and info["n_warmup"] == 20 and info["n_post_warmup"] == 180
    assert info["prompt_len_min"] == 64 and info["prompt_len_max"] == 16384
    assert info["decode_len_min"] == 16 and info["decode_len_max"] == 512
    assert [r.idx for r in s if r.warmup] == list(range(20))
    assert info["post_warmup_distinct_prompt_lens"] >= 150
    assert info["distinct_decode_lens"] >= 120
    post = [r.prompt_len for r in s if not r.warmup]
    # log-uniform coverage: every octave between 64 and 16384 is hit post-warmup
    for lo in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
        assert any(lo <= p < 2 * lo for p in post), lo


def test_prompt_tokens_deterministic_length():
    r = h.build_schedule()[5]
    toks = h.make_prompt_tokens(r)
    assert len(toks) == r.prompt_len and toks == h.make_prompt_tokens(r)


# ---------------------------------------------------------------------------------------------------- gates
def test_ols_slope_exact():
    assert h.ols_slope([3.0] * 10) == 0.0
    assert h.ols_slope([2.0 * i + 1 for i in range(50)]) == pytest.approx(2.0)


def test_gate_passes_flat():
    g = h.drift_gate([4096.0] * 200)
    assert g["passed"] and g["max_post_warmup_drift_mib"] == 0.0 and g["excess_drift_mib"] == 0.0


def test_gate_passes_noisy_zero():
    rng = random.Random(7)
    series = [8000.0 + rng.uniform(-0.75, 0.75) for _ in range(200)]
    g = h.drift_gate(series)
    assert g["passed"], g
    assert abs(g["ols_slope_mib_per_req"]) < 0.01


def test_gate_passes_warmup_stairstep_then_flat():
    series = [1000.0 + 64.0 * min(i, 10) for i in range(20)] + [1640.0] * 180
    assert h.drift_gate(series)["passed"]


def test_gate_fails_half_mib_per_request_leak():
    rng = random.Random(9)
    series = [5000.0 + rng.uniform(-0.5, 0.5) + 0.5 * max(0, i - 20) for i in range(200)]
    g = h.drift_gate(series)
    assert not g["passed"]
    assert not g["drift_ok"] and not g["slope_ok"]
    assert g["ols_slope_mib_per_req"] == pytest.approx(0.5, abs=0.02)
    assert g["max_post_warmup_drift_mib"] > 80.0


def test_gate_fails_late_single_step():
    series = [2000.0] * 150 + [2032.0] * 50
    assert not h.drift_gate(series)["passed"]


def test_gate_rejects_short_series():
    with pytest.raises(ValueError):
        h.drift_gate([1.0] * 20)


# --------------------------------------------------------------------------------------------- dry-run CLI
def test_dry_run_in_process_touches_no_gpu(tmp_path, monkeypatch):
    real_open = builtins.open

    def guarded_open(path, *a, **k):
        p = str(path)
        assert not p.startswith(("/dev/kfd", "/dev/dri", "/sys/class/drm", "/proc/")), p
        return real_open(path, *a, **k)

    def boom(*_a, **_k):
        raise AssertionError("GPU/network/subprocess touched in dry-run")

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(h, "read_vram_used_mib", boom)
    monkeypatch.setattr(h, "read_rss_mib", boom)
    monkeypatch.setattr(h, "post_completion", boom)
    monkeypatch.setattr(h.urllib.request, "urlopen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    out = tmp_path / "r.json"
    assert h.main(["--dry-run", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["gpu_touched"] is False and rec["network_touched"] is False


def test_dry_run_cli_subprocess(tmp_path):
    out = tmp_path / "receipt.json"
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1"}
    proc = subprocess.run([sys.executable, "-I", str(HARNESS), "--dry-run", "--out", str(out)],
                          check=False, capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1])["passed"] is True
    rec = json.loads(out.read_text())
    assert rec["schema"] == h.SCHEMA and rec["mode"] == "dry-run"
    assert rec["gpu_touched"] is False and rec["network_touched"] is False
    assert rec["env"]["HIP_VISIBLE_DEVICES"] == "-1"
    assert rec["schedule_sha256"] == h.schedule_digest(h.build_schedule(141))
    assert rec["schedule_summary"]["ok"] is True
    assert rec["gate_selftest"] == {"flat_passed": True, "leak_0p5_mib_per_req_failed": True}
    assert rec["required_server_config"]["cache_ram_mib"] == 0


def test_live_mode_refused_without_gpu(tmp_path):
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1"}
    proc = subprocess.run([sys.executable, "-I", str(HARNESS), "--out", str(tmp_path / "x.json")],
                          check=False, capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode != 0 and "refused" in proc.stderr
    assert not (tmp_path / "x.json").exists()
