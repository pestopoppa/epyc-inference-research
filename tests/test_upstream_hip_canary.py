"""Unit tests for scripts/utils/upstream_hip_canary.py."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
import urllib.error

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "utils"))

import upstream_hip_canary as mod  # noqa: E402


def _bench_record(
    *,
    build_number: int,
    build_commit: str,
    n_prompt: int,
    n_gen: int,
    flash_attn: int,
    tok_s: float,
    sample0_tok_s: float | None = None,
    n_samples: int = 10,
    gpu_info: str = "AMD Radeon Test",
) -> dict:
    """Build a synthetic llama-bench JSONL row with realistic samples_ns/samples_ts."""
    n_tokens = n_prompt + n_gen
    first = sample0_tok_s if sample0_tok_s is not None else tok_s
    samples_ts = [first] + [tok_s] * (n_samples - 1)
    samples_ns = [int(round((n_tokens * 1e9) / ts)) for ts in samples_ts]
    avg_ts = sum(samples_ts) / len(samples_ts)
    return {
        "build_number": build_number,
        "build_commit": build_commit,
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "n_depth": 0,
        "flash_attn": flash_attn,
        "avg_ts": avg_ts,
        "samples_ts": samples_ts,
        "samples_ns": samples_ns,
        "gpu_info": gpu_info,
        "type_k": "f16",
        "type_v": "f16",
    }


def _make_offline_bucket_fixture() -> dict:
    """Synthetic multi-build HF bucket fixture covering lockstep & edge cases."""
    # Include b9986 to verify numerical (not lexicographic) build sorting:
    # lexicographically "b9986" > "b12826", numerically 9986 < 12765 < 12826.
    tree = [
        {"type": "directory", "path": "b9986"},
        {"type": "directory", "path": "b12765"},
        {"type": "directory", "path": "b12826"},
    ]

    files = {
        # Older build b9986 (must NOT be chosen as latest)
        "b9986/gfx1151/Qwen3.8-27B/Q8_0.jsonl": [
            _bench_record(
                build_number=9986, build_commit="old9986",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=5.0,
            ),
        ],
        # --- b12765 (prev) ---
        "b12765/gfx1151/Qwen3.8-27B/Q8_0.jsonl": [
            # Lockstep GAIN: +3.0% on gfx1151 and +2.5% on gfx1201 (tg128/fa1)
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=10.0,
            ),
            # Lockstep REGRESSION: -2.5% on gfx1151 and -3.0% on gfx1201 (pp512/fa1)
            # Also plant a wild cold sample-0 outlier (200 tok/s vs 400 steady)
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=512, n_gen=0, flash_attn=1, tok_s=400.0, sample0_tok_s=200.0,
            ),
            # Sub-threshold drift: +1.5% on both GPUs (tg128/fa0)
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=0, tok_s=10.0,
            ),
        ],
        "b12765/gfx1201/Qwen3.8-27B/Q8_0.jsonl": [
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=20.0,
            ),
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=512, n_gen=0, flash_attn=1, tok_s=1500.0, sample0_tok_s=1100.0,
            ),
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=0, tok_s=20.0,
            ),
        ],
        # Opposite-sign move on Qwen3.6-35B-A3B/Q4_K_M (+4% gfx1151, -4% gfx1201 -> NOT lockstep)
        "b12765/gfx1151/Qwen3.6-35B-A3B/Q4_K_M.jsonl": [
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=50.0,
            ),
        ],
        "b12765/gfx1201/Qwen3.6-35B-A3B/Q4_K_M.jsonl": [
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=100.0,
            ),
        ],
        # Single-GPU-only jump on A3B/Q8_0 (gfx1151 only, absent on gfx1201)
        "b12765/gfx1151/Qwen3.6-35B-A3B/Q8_0.jsonl": [
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=0, tok_s=47.0,
            ),
        ],
        # Non-target model / quant (must be filtered out)
        "b12765/gfx1151/Qwen3.5-0.8B/Q8_0.jsonl": [
            _bench_record(
                build_number=12765, build_commit="9c003a97a",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=200.0,
            ),
        ],
        # --- b12826 (curr) ---
        "b12826/gfx1151/Qwen3.8-27B/Q8_0.jsonl": [
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=10.30,  # +3.0%
            ),
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=512, n_gen=0, flash_attn=1, tok_s=390.0, sample0_tok_s=500.0,  # -2.5% steady
            ),
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=0, tok_s=10.15,  # +1.5%
            ),
        ],
        "b12826/gfx1201/Qwen3.8-27B/Q8_0.jsonl": [
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=20.50,  # +2.5%
            ),
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=512, n_gen=0, flash_attn=1, tok_s=1455.0, sample0_tok_s=1900.0,  # -3.0% steady
            ),
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=0, tok_s=20.30,  # +1.5%
            ),
        ],
        "b12826/gfx1151/Qwen3.6-35B-A3B/Q4_K_M.jsonl": [
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=52.0,  # +4.0%
            ),
        ],
        "b12826/gfx1201/Qwen3.6-35B-A3B/Q4_K_M.jsonl": [
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=96.0,  # -4.0%
            ),
        ],
        "b12826/gfx1151/Qwen3.6-35B-A3B/Q8_0.jsonl": [
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=0, tok_s=49.35,  # +5.0%
            ),
        ],
        "b12826/gfx1151/Qwen3.5-0.8B/Q8_0.jsonl": [
            _bench_record(
                build_number=12826, build_commit="8e23278c7",
                n_prompt=0, n_gen=128, flash_attn=1, tok_s=250.0,
            ),
        ],
    }
    return {"tree": tree, "files": files}


def test_offline_bucket_delta_parsing_and_lockstep_detection(tmp_path: Path):
    fixture_path = tmp_path / "bucket_fixture.json"
    fixture_path.write_text(json.dumps(_make_offline_bucket_fixture()), encoding="utf-8")
    out_path = tmp_path / "canary_out.json"

    rc = mod.main(["--offline-fixture", str(fixture_path), "--json-out", str(out_path)])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))

    assert report["status"] == "ok"
    assert report["ok"] is True
    assert report["prev_build"] == "b12765"
    assert report["curr_build"] == "b12826"
    assert report["commits_by_build"] == {"b12765": ["9c003a97a"], "b12826": ["8e23278c7"]}
    assert report["cdna2_blind_spot"] == (
        "RDNA canary blind to CDNA2 MFMA / wave64 DPP / q8_0-KV / spec verify"
    )

    # Non-target Qwen3.5-0.8B must be excluded
    assert all(d["model"] != "Qwen3.5-0.8B" for d in report["deltas"])

    # Exactly two dual-GPU lockstep jumps: tg128/fa1 (+3.0%/+2.5%) and pp512/fa1 (-2.5%/-3.0%)
    jumps = {(j["model"], j["quant"], j["metric"]): j for j in report["lockstep_jumps"]}
    assert set(jumps.keys()) == {
        ("Qwen3.8-27B", "Q8_0", "tg128/fa1"),
        ("Qwen3.8-27B", "Q8_0", "pp512/fa1"),
    }

    gain = jumps[("Qwen3.8-27B", "Q8_0", "tg128/fa1")]
    assert gain["direction"] == "gain"
    assert gain["delta_pct_by_gpu"]["gfx1151"] == pytest.approx(3.0, abs=1e-2)
    assert gain["delta_pct_by_gpu"]["gfx1201"] == pytest.approx(2.5, abs=1e-2)
    assert gain["cdna2_blind_spot"] == mod.CDNA2_BLIND_SPOT

    reg = jumps[("Qwen3.8-27B", "Q8_0", "pp512/fa1")]
    assert reg["direction"] == "regression"
    # Sample-0 cold/hot outliers (200/500 and 1100/1900) were dropped cleanly!
    assert reg["delta_pct_by_gpu"]["gfx1151"] == pytest.approx(-2.5, abs=1e-2)
    assert reg["delta_pct_by_gpu"]["gfx1201"] == pytest.approx(-3.0, abs=1e-2)

    # Opposite-sign A3B/Q4_K_M and single-GPU A3B/Q8_0 must NOT be lockstep jumps
    singles = {(s["model"], s["quant"], s["metric"]): s for s in report["single_gpu_jumps"]}
    assert singles[("Qwen3.6-35B-A3B", "Q4_K_M", "tg128/fa1")]["reason"] == "no_dual_gpu_consensus"
    assert singles[("Qwen3.6-35B-A3B", "Q8_0", "tg128/fa0")]["reason"] == "single_gpu_only"
    assert report["summary"]["lockstep_gain_count"] == 1
    assert report["summary"]["lockstep_regression_count"] == 1


def test_offline_directory_fixture_mode(tmp_path: Path):
    fixture = _make_offline_bucket_fixture()
    root = tmp_path / "bucket_dir"
    for rel, records in fixture["files"].items():
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    report = mod.poll_offline_fixture(root)
    assert report["prev_build"] == "b12765"
    assert report["curr_build"] == "b12826"
    assert report["summary"]["lockstep_jump_count"] == 2
    assert report["cdna2_blind_spot"] == mod.CDNA2_BLIND_SPOT


def test_graceful_offline_fallback_on_network_error(tmp_path: Path, monkeypatch):
    def _boom(*args, **kwargs):
        raise urllib.error.URLError("offline test network disabled")

    monkeypatch.setattr(mod, "poll_live_bucket", _boom)

    out_path = tmp_path / "offline_report.json"
    rc = mod.main(["--json-out", str(out_path)])
    assert rc == 0
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    assert rep["status"] == "offline_unavailable"
    assert rep["ok"] is False
    assert rep["mode"] == "offline_fallback"
    assert rep["cdna2_blind_spot"] == mod.CDNA2_BLIND_SPOT
    assert rep["lockstep_jumps"] == []

    # --strict-network exits 2 when unavailable
    rc_strict = mod.main(["--strict-network", "--json-out", str(out_path)])
    assert rc_strict == 2

    # With --fallback-fixture, gracefully falls back to local fixture
    fixture_path = tmp_path / "fallback.json"
    fixture_path.write_text(json.dumps(_make_offline_bucket_fixture()), encoding="utf-8")
    out_fb = tmp_path / "fallback_out.json"
    rc_fb = mod.main(["--fallback-fixture", str(fixture_path), "--json-out", str(out_fb)])
    assert rc_fb == 0
    rep_fb = json.loads(out_fb.read_text(encoding="utf-8"))
    assert rep_fb["status"] == "offline_fallback"
    assert rep_fb["ok"] is True
    assert rep_fb["summary"]["lockstep_jump_count"] == 2


def _brute_force_exact_p(diffs: list[float], alternative: str) -> float:
    obs = sum(diffs)
    eps = 1e-12 * max(1.0, abs(obs), sum(abs(d) for d in diffs))
    exceed = 0
    total = 1 << len(diffs)
    for signs in itertools.product((-1.0, 1.0), repeat=len(diffs)):
        val = sum(s * d for s, d in zip(signs, diffs))
        if alternative == "two-sided":
            if abs(val) >= abs(obs) - eps:
                exceed += 1
        elif alternative == "greater":
            if val >= obs - eps:
                exceed += 1
        elif alternative == "less":
            if val <= obs + eps:
                exceed += 1
    return exceed / total


def test_ab_ba_sign_perm_test_exact_n6_matches_bruteforce():
    # n = 6 all-positive shift -> exact two-sided p = 2 / 64 = 0.03125
    a = [10.0, 10.1, 9.9, 10.2, 10.0, 9.8]
    b = [10.4, 10.5, 10.3, 10.5, 10.4, 10.2]
    diffs = [y - x for x, y in zip(a, b)]

    res = mod.ab_ba_sign_perm_test(a, b, alpha=0.05)
    assert res["n"] == 6
    assert res["method"] == "exact"
    assert res["n_permutations"] == 64
    assert res["seed"] is None
    assert res["p_value"] == pytest.approx(2.0 / 64.0)
    assert res["p_value"] == pytest.approx(_brute_force_exact_p(diffs, "two-sided"))
    assert res["significant"] is True
    assert res["valid"] is True

    # Mixed-sign differences tested across all three alternatives against brute force
    a_mix = [10.0, 10.5, 10.0, 10.2, 9.8, 10.1]
    b_mix = [10.4, 10.3, 10.6, 10.5, 9.7, 10.3]
    diffs_mix = [y - x for x, y in zip(a_mix, b_mix)]
    for alt in ("two-sided", "greater", "less"):
        r = mod.ab_ba_sign_perm_test(a_mix, b_mix, alpha=0.05, alternative=alt)
        assert r["method"] == "exact"
        assert r["p_value"] == pytest.approx(_brute_force_exact_p(diffs_mix, alt))


def test_ab_ba_sign_perm_test_exact_boundary_n20():
    # n = 20 still uses exact meet-in-the-middle over 2^20 = 1,048,576 flips
    a = [100.0 + 0.1 * i for i in range(20)]
    b = [x + 1.5 for x in a]
    res = mod.ab_ba_sign_perm_test(a, b, alpha=0.05)
    assert res["n"] == 20
    assert res["method"] == "exact"
    assert res["n_permutations"] == 1 << 20
    assert res["p_value"] == pytest.approx(2.0 / (1 << 20))
    assert res["significant"] is True


def test_ab_ba_sign_perm_test_mc_n25_deterministic_and_sensitive():
    # n = 25 > 20 triggers deterministic seeded Monte Carlo
    a = [20.0 + (i % 5) * 0.1 for i in range(25)]
    b_strong = [x + 0.8 for x in a]

    r1 = mod.ab_ba_sign_perm_test(a, b_strong, alpha=0.05, n_mc=20000, seed=123)
    r2 = mod.ab_ba_sign_perm_test(a, b_strong, alpha=0.05, n_mc=20000, seed=123)
    assert r1 == r2
    assert r1["n"] == 25
    assert r1["method"] == "monte_carlo"
    assert r1["n_permutations"] == 20000
    assert r1["seed"] == 123
    assert r1["p_value"] == pytest.approx(1.0 / 20001.0)
    assert r1["significant"] is True

    # Symmetric near-null differences at n = 25 must NOT be significant
    b_null = [x + (0.05 if i % 2 == 0 else -0.05) for i, x in enumerate(a)]
    r_null = mod.ab_ba_sign_perm_test(a, b_null, alpha=0.05, n_mc=5000, seed=7)
    assert r_null["method"] == "monte_carlo"
    assert r_null["p_value"] > 0.2
    assert r_null["significant"] is False


def test_ab_ba_sign_perm_test_validation_and_metadata_gate():
    # Fail-closed sample validation
    with pytest.raises(ValueError, match="empty"):
        mod.ab_ba_sign_perm_test([], [])
    with pytest.raises(ValueError, match="equal length"):
        mod.ab_ba_sign_perm_test([1.0, 2.0], [1.0])
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite and strictly positive"):
            mod.ab_ba_sign_perm_test([1.0, bad], [1.0, 2.0])

    # Nested raw samples with drop_sample0 removes cold-start outlier
    a_raw = [[5.0, 10.0, 10.0], [5.0, 10.0, 10.0], [5.0, 10.0, 10.0],
             [5.0, 10.0, 10.0], [5.0, 10.0, 10.0], [5.0, 10.0, 10.0]]
    b_raw = [[5.0, 11.0, 11.0], [5.0, 11.0, 11.0], [5.0, 11.0, 11.0],
             [5.0, 11.0, 11.0], [5.0, 11.0, 11.0], [5.0, 11.0, 11.0]]
    res_raw = mod.ab_ba_sign_perm_test(a_raw, b_raw, drop_sample0=True)
    assert res_raw["mean_a"] == pytest.approx(10.0)
    assert res_raw["mean_b"] == pytest.approx(11.0)
    assert res_raw["significant"] is True

    # Residency & thermal metadata gate: pass vs fail
    a = [10.0] * 6
    b = [10.5] * 6
    ok_meta = {"vram_mb": 28400.0, "kfd_procs": 1, "temp_c": 68.0, "ggml_linkage_ok": True}
    res_ok = mod.ab_ba_sign_perm_test(a, b, metadata_a=ok_meta, metadata_b=ok_meta)
    assert res_ok["metadata_gate"]["checked"] is True
    assert res_ok["metadata_gate"]["passed"] is True
    assert res_ok["valid"] is True
    assert res_ok["significant"] is True

    bad_meta = {"vram_mb": 0.0, "kfd_procs": 0, "dimm_temp_c": 89.0, "throttled": True}
    res_bad = mod.ab_ba_sign_perm_test(a, b, metadata_a=ok_meta, metadata_b=bad_meta)
    assert res_bad["metadata_gate"]["passed"] is False
    assert len(res_bad["metadata_gate"]["reasons"]) == 4
    assert res_bad["valid"] is False
    assert res_bad["significant"] is False

    with pytest.raises(ValueError, match="metadata gate failed"):
        mod.ab_ba_sign_perm_test(
            a, b, metadata_a=ok_meta, metadata_b=bad_meta, strict_metadata=True
        )


def test_holm_bonferroni_sequence_mapping_and_monotonicity():
    # Textbook step-down adjustment: sorted [0.005, 0.011, 0.018, 0.04]
    # multipliers [4, 3, 2, 1] -> [0.02, 0.033, 0.036, 0.04]
    adj = mod.holm_bonferroni([0.04, 0.005, 0.018, 0.011])
    assert adj == pytest.approx([0.04, 0.02, 0.036, 0.033])

    # Step-down monotonicity enforcement: [0.01, 0.012, 0.05]
    # 3*0.01=0.03, 2*0.012=0.024 -> clamped up to 0.03, 1*0.05=0.05
    adj_mono = mod.holm_bonferroni([0.012, 0.05, 0.01])
    assert adj_mono == pytest.approx([0.03, 0.05, 0.03])

    # Mapping input preserves keys and caps at 1.0
    p_map = {"pp512/fa0": 0.01, "pp512/fa1": 0.5, "tg128/fa0": 0.02, "tg128/fa1": 0.8}
    adj_map = mod.holm_bonferroni(p_map)
    assert adj_map == pytest.approx(
        {"pp512/fa0": 0.04, "tg128/fa0": 0.06, "pp512/fa1": 1.0, "tg128/fa1": 1.0}
    )

    decision = mod.holm_bonferroni_decide(p_map, alpha=0.05)
    assert decision["rejected"] == {
        "pp512/fa0": True,
        "pp512/fa1": False,
        "tg128/fa0": False,
        "tg128/fa1": False,
    }

    assert mod.holm_bonferroni([]) == []
    assert mod.holm_bonferroni({}) == {}

    for invalid in (-0.01, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            mod.holm_bonferroni([0.01, invalid])
