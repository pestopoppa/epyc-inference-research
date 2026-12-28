"""Offline tests for V141-BF16-ACT-QWEN4-GFX90A-AB-1 runner (no GPU, no network, no llama.cpp execution)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "benchmark" / "v141_bf16_act_qwen4_ab.py"

_spec = importlib.util.spec_from_file_location("v141_bf16_act_qwen4_ab", RUNNER)
r = importlib.util.module_from_spec(_spec)
sys.modules["v141_bf16_act_qwen4_ab"] = r
_spec.loader.exec_module(r)

DEV = "ggml_cuda_init: found 1 ROCm devices:\n  Device 0: AMD Instinct MI210, gfx90a:sramecc+:xnack- (0x90a), VMM: no, Wave Size: 64\n"
OK = "llama_context: resolve_act_type: act_type = bf16\n"


def fb(reason: str) -> str:
    return f"llama_context: resolve_act_type: act_type = bf16 is not used, {reason} - using f32\n"


REASONS = {
    "tensor_split": "the tensor split mode is not supported",
    "lora": "LoRA adapters are not supported",
    "moe_cache": "the MoE cache is not supported",
    "eval_callback": "eval callbacks are not supported",
    "cpu_layer": "layer 47 is on the CPU",
    "kv_not_offloaded": "the KV cache must be offloaded",
    "unsupported_arch": "the model architecture is not supported",
}


# ============================================================================================ resolver
def test_parse_success():
    res = r.parse_resolver_log(DEV + OK)
    assert res.resolved_type == "bf16" and res.reason is None
    assert res.n_success_lines == 1 and res.n_fallback_lines == 0
    assert res.has_gfx90a and len(res.devices) == 1


@pytest.mark.parametrize("name,reason", sorted(REASONS.items()))
def test_parse_each_fallback_reason(name, reason):
    res = r.parse_resolver_log(DEV + fb(reason))
    assert res.fell_back
    assert res.resolved_type == "f32"
    assert res.requested_type == "bf16"
    assert res.reason == reason
    assert res.n_success_lines == 0  # fallback line must not be mistaken for a success line


def test_parse_missing_line():
    res = r.parse_resolver_log(DEV + "llama_context: n_ctx = 4096\n")
    assert res.resolved_type is None and res.reason is None and not res.fell_back


def test_parse_reason_with_dash_inside():
    res = r.parse_resolver_log(fb("op MUL_MAT - variant x is not supported on ROCm0"))
    assert res.reason == "op MUL_MAT - variant x is not supported on ROCm0"
    assert res.resolved_type == "f32"


def test_require_bf16_ok():
    assert r.require_bf16(DEV + OK).resolved_type == "bf16"


def test_require_bf16_aborts_on_fallback_even_after_success():
    # re-reservation flips the outcome: success first, fallback later -> must abort
    with pytest.raises(r.ResolverAbort, match="fell back"):
        r.require_bf16(DEV + OK + fb("the MoE cache is not supported"))


def test_require_bf16_aborts_silent_fallback_no_line():
    with pytest.raises(r.ResolverAbort, match="silent"):
        r.require_bf16(DEV + "llama_context: graph nodes = 1234\n")


def test_require_bf16_aborts_on_resolved_f32_success_line():
    with pytest.raises(r.ResolverAbort, match="expected bf16"):
        r.require_bf16(DEV + "llama_context: resolve_act_type: act_type = f32\n")


def test_require_bf16_requires_gfx90a():
    with pytest.raises(r.ResolverAbort, match="gfx90a"):
        r.require_bf16(OK)
    other = "  Device 0: AMD Radeon RX 7900 XTX, gfx1100 (0x1100)\n"
    with pytest.raises(r.ResolverAbort, match="gfx90a"):
        r.require_bf16(other + OK)
    assert r.require_bf16(OK, require_gfx90a=False).resolved_type == "bf16"


# ====================================================================================== fallback matrix
def test_fallback_case_set_and_args():
    cases = {c.name: c for c in r.fallback_cases(lora_path="/x/a.gguf")}
    assert set(cases) == set(REASONS)
    assert cases["tensor_split"].extra_args == ("-sm", "tensor")
    assert cases["lora"].extra_args == ("--lora", "/x/a.gguf")
    assert cases["cpu_layer"].extra_args == ("-ngl", "0")
    assert cases["kv_not_offloaded"].extra_args == ("-nkvo",)
    assert cases["eval_callback"].binary == "eval_callback"
    assert cases["unsupported_arch"].model == "unsupported_arch"


@pytest.mark.parametrize("case", r.fallback_cases(), ids=lambda c: c.name)
def test_fallback_contract_pass(case):
    out = r.check_fallback_case(case, DEV + fb(REASONS[case.name]))
    assert out["pass"], out


@pytest.mark.parametrize("case", r.fallback_cases(), ids=lambda c: c.name)
def test_fallback_contract_failure_when_bf16_resolves(case):
    out = r.check_fallback_case(case, DEV + OK)
    assert not out["pass"]
    assert out["failure"] == "contract_failure_resolved_bf16"


def test_fallback_wrong_reason_and_missing_line():
    case = {c.name: c for c in r.fallback_cases()}["kv_not_offloaded"]
    out = r.check_fallback_case(case, fb("the tensor split mode is not supported"))
    assert not out["pass"] and out["failure"].startswith("reason_mismatch")
    out = r.check_fallback_case(case, DEV)
    assert not out["pass"] and out["failure"] == "no_fallback_line"


def test_cpu_layer_regex_requires_number():
    case = {c.name: c for c in r.fallback_cases()}["cpu_layer"]
    assert r.check_fallback_case(case, fb("layer 0 is on the CPU"))["pass"]
    assert not r.check_fallback_case(case, fb("layer N is on the CPU"))["pass"]


def test_fallback_matrix_summary():
    cases = r.fallback_cases()
    results = [r.check_fallback_case(c, fb(REASONS[c.name])) for c in cases]
    s = r.evaluate_fallback_matrix(results, cases)
    assert s["pass"] and s["complete"] and not s["contract_failures"]
    results[0] = r.check_fallback_case(cases[0], OK)
    results[1] = {"case": cases[1].name, "skipped": True, "pass": False}
    s = r.evaluate_fallback_matrix(results, cases)
    assert not s["pass"] and not s["complete"]
    assert s["contract_failures"] == [cases[0].name]
    assert s["skipped"] == [cases[1].name]
    s = r.evaluate_fallback_matrix(results[:3], cases)
    assert len(s["missing"]) == len(cases) - 3


# ============================================================================================== FP64 KL
def test_kl_identical_zero():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((33, 5000)).astype(np.float32) * 5
    kl = r.kl_per_position(a, a)
    assert kl.dtype == np.float64 and np.all(kl == 0.0)
    rep = r.kl_from_arrays(a, a, chunk_rows=7)
    assert rep.passed and rep.mean == 0.0 and rep.max == 0.0 and rep.n_positions == 33 and rep.top1_changes == 0


def test_kl_analytic_two_class():
    # p = (1/2, 1/2), q = (1/4, 3/4) -> KL = 0.5*ln(4/3)
    p = np.array([[0.0, 0.0]], dtype=np.float32)
    q = np.array([[0.0, math.log(3.0)]], dtype=np.float32)
    got = r.kl_per_position(p, q)[0]
    assert got == pytest.approx(0.5 * math.log(4.0 / 3.0), rel=1e-7)


def test_kl_float64_precision_tiny_difference():
    d = 1e-4
    p = np.array([[0.0, 0.0]], dtype=np.float32)
    q = np.array([[0.0, d]], dtype=np.float32)
    dq = float(np.float32(d))
    q1 = 1.0 / (1.0 + math.exp(dq))
    exact = 0.5 * math.log(0.5 / q1) + 0.5 * math.log(0.5 / (1.0 - q1))  # ~ d^2/8 = 1.25e-9
    got = float(r.kl_per_position(p, q)[0])
    assert got == pytest.approx(exact, rel=1e-6)
    assert got > 0


def test_kl_shift_invariance_large_logits():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 2000))
    b = a + 0.05 * rng.standard_normal(a.shape)
    base = r.kl_per_position(a, b)
    shifted = r.kl_per_position(a + 3e4, b - 3e4)
    np.testing.assert_allclose(shifted, base, rtol=1e-6, atol=1e-12)
    assert np.all(np.isfinite(shifted))


def test_log_softmax_fp64_normalised():
    x = np.array([[1000.0, 0.0, -1000.0]], dtype=np.float32)
    ls = r.log_softmax_fp64(x)
    assert ls.dtype == np.float64
    assert np.exp(ls).sum() == pytest.approx(1.0, abs=1e-15)


def test_kl_breach_max_aborts_immediately_on_first_bad_chunk():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((40, 100)).astype(np.float32)
    b = a.copy()
    b[13] = 0.0
    b[13, int(np.argmin(a[13]))] = 50.0  # large divergence at position 13
    s = r.StreamingKL()
    s.update(a[:10], b[:10])
    with pytest.raises(r.KLBreach, match="position 13"):
        s.update(a[10:20], b[10:20])
    assert s.chunks == 2 and s.n_positions == 10  # breaching chunk not accumulated, no later chunks run


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", ["p", "q"])
def test_kl_nonfinite_abort(bad, side):
    a = np.zeros((8, 16), dtype=np.float32)
    b = a.copy()
    (a if side == "p" else b)[5, 3] = bad
    with pytest.raises(r.KLBreach, match="nonfinite"):
        r.kl_from_arrays(a, b, chunk_rows=4)


def test_kl_mean_gate_breach_at_finalize():
    # KL(two-class, logits [0,0] vs [0,d]) ~ d^2/8; d=0.286 -> ~0.0102 everywhere:
    # below max (0.10) and p95 (0.02) budgets but mean > 0.005
    n = 50
    p = np.zeros((n, 2))
    q = np.tile(np.array([0.0, 0.286]), (n, 1))
    s = r.StreamingKL()
    kl = s.update(p, q)
    assert np.all(kl < r.KL_MAX_MAX) and np.all(kl < r.KL_P95_MAX) and kl.mean() > r.KL_MEAN_MAX
    rep = s.finalize(raise_on_fail=False)
    assert not rep.passed and any("mean" in b for b in rep.breaches)
    with pytest.raises(r.KLBreach, match="mean"):
        s.finalize()


def test_kl_p95_gate_breach_at_finalize():
    n = 100
    p = np.zeros((n, 2))
    q = np.zeros((n, 2))
    q[:10, 1] = 0.6  # KL ~ 0.6^2/8 = 0.045 in 10% of positions -> p95 breach, mean ~0.0045 ok
    rep = r.kl_from_arrays(p, q, raise_on_fail=False)
    assert rep.max < r.KL_MAX_MAX
    assert rep.mean <= r.KL_MEAN_MAX
    assert rep.p95 > r.KL_P95_MAX
    assert [b for b in rep.breaches if b.startswith("p95")] and len(rep.breaches) == 1


def test_kl_from_npy_requires_float32(tmp_path):
    a = np.zeros((3, 8), dtype=np.float32)
    np.save(tmp_path / "f32.npy", a)
    np.save(tmp_path / "bf16.npy", a)
    np.save(tmp_path / "f64.npy", a.astype(np.float64))
    assert r.kl_from_npy(tmp_path / "f32.npy", tmp_path / "bf16.npy").passed
    with pytest.raises(r.RunnerAbort, match="float32"):
        r.kl_from_npy(tmp_path / "f32.npy", tmp_path / "f64.npy")


def test_kl_shape_mismatch():
    with pytest.raises(r.RunnerAbort):
        r.kl_from_arrays(np.zeros((2, 3)), np.zeros((2, 4)))


# ============================================================================================ ABBA + CI
def test_grid_cells():
    cells = r.grid_cells()
    assert len(cells) == 8
    assert {(c.n_prompt, c.n_parallel, c.n_ubatch) for c in cells} == {
        (p, n, u) for p in (2048, 8192) for n in (1, 4) for u in (128, 512)
    }
    assert all(c.n_gen == 256 for c in cells)


def test_abba_order_and_balance():
    cells = r.grid_cells()
    sched = r.abba_schedule(cells, n_blocks=2)
    assert r.check_abba_balance(sched)
    assert len(sched) == 8 * (1 + 2 * 4)
    first = [s["arm"] for s in sched[:9]]
    assert first == ["ref_v14"] + ["cand_f32", "cand_bf16", "cand_bf16", "cand_f32"] * 2
    timed = [s for s in sched if s["block"] is not None]
    assert sum(s["arm"] == "cand_f32" for s in timed) == sum(s["arm"] == "cand_bf16" for s in timed) == 32
    # mean slot position equal for both arms -> linear drift cancels
    pos = {"cand_f32": [], "cand_bf16": []}
    for s in timed:
        pos[s["arm"]].append(s["slot"])
    assert np.mean(pos["cand_f32"]) == np.mean(pos["cand_bf16"]) == 1.5
    bad = [dict(s) for s in sched]
    bad[1]["role"], bad[2]["role"] = "B", "A"
    assert not r.check_abba_balance(bad)
    assert all(s["arm"] != "ref_v14" for s in r.abba_schedule(cells, 1, ref_sanity=False))


def test_t_crit_values():
    assert r.t_crit_95(1) == pytest.approx(12.706, abs=1e-3)
    assert r.t_crit_95(3) == pytest.approx(3.182, abs=1e-3)
    assert r.t_crit_95(15) == pytest.approx(2.131, abs=1e-3)
    assert r.t_crit_95(40) == pytest.approx(2.0211, abs=2e-4)
    assert r.t_crit_95(60) == pytest.approx(2.0003, abs=2e-4)
    assert r.t_crit_95(120) == pytest.approx(1.9799, abs=2e-4)
    assert r.t_crit_95(10**7) == pytest.approx(1.95996, abs=1e-4)
    vals = [r.t_crit_95(d) for d in range(1, 200)]
    assert all(x > y for x, y in zip(vals, vals[1:]))
    with pytest.raises(ValueError):
        r.t_crit_95(0)


def test_mean_ci95_hand_computed():
    # values 0.04, 0.06, 0.08, 0.10: mean 0.07, sd = sqrt(0.002/3), t3 = 3.182446
    res = r.mean_ci95([0.04, 0.06, 0.08, 0.10])
    sd = math.sqrt(0.002 / 3)
    half = 3.1824463 * sd / 2.0
    assert res["mean"] == pytest.approx(0.07)
    assert res["sd"] == pytest.approx(sd)
    assert res["ci95"][0] == pytest.approx(0.07 - half)
    assert res["ci95"][1] == pytest.approx(0.07 + half)
    assert res["ci95"][0] == pytest.approx(0.028915, abs=1e-6)
    assert r.mean_ci95([0.1])["ci95"] == [None, None]
    assert r.mean_ci95([])["mean"] is None


def _obs(cell, blk, a_pf, b_pf, a_dc, b_dc):
    out = []
    for slot, role in enumerate(r.ABBA_ORDER):
        i = 0 if slot < 2 else 1
        pf = (a_pf if role == "A" else b_pf)[i]
        dc = (a_dc if role == "A" else b_dc)[i]
        out.append({"cell": cell, "block": blk, "slot": slot, "role": role, "prefill_ts": pf, "decode_ts": dc})
    return out


def test_pairing_hand_computed():
    obs = _obs("c1", 0, (1000, 1020), (1100, 1140), (50, 52), (49, 50))
    obs += _obs("c1", 1, (990, 1010), (1060, 1080), (51, 51), (50, 51))
    obs.append({"cell": "c1", "block": None, "role": "sanity", "prefill_ts": 1.0, "decode_ts": 1.0})
    pairs = r.pair_blocks(obs)
    assert len(pairs) == 2
    assert pairs[0]["prefill_gain"] == pytest.approx(1120 / 1010 - 1)
    assert pairs[0]["decode_regression"] == pytest.approx(1 - 49.5 / 51)
    assert pairs[1]["prefill_gain"] == pytest.approx(1070 / 1000 - 1)
    assert pairs[1]["decode_regression"] == pytest.approx(1 - 50.5 / 51)


def test_block_pair_rejects_incomplete_or_invalid():
    with pytest.raises(r.RunnerAbort):
        r.block_pair([1.0], [1.0, 1.0])
    with pytest.raises(r.RunnerAbort):
        r.block_pair([1.0, 0.0], [1.0, 1.0])
    with pytest.raises(r.RunnerAbort):
        r.block_pair([1.0, float("nan")], [1.0, 1.0])


def _pairs(gains, regs):
    return [{"cell": f"c{i}", "block": 0, "prefill_gain": g, "decode_regression": d}
            for i, (g, d) in enumerate(zip(gains, regs))]


def test_perf_gates_pass():
    res = r.evaluate_perf_gates(_pairs([0.08, 0.09, 0.07, 0.085], [0.0, 0.01, -0.005, 0.005]))
    assert res["pass"], res["fail_reasons"]
    assert res["prefill_gain_ci95_lower"] > 0


def test_perf_gates_fail_prefill_below_5pct():
    res = r.evaluate_perf_gates(_pairs([0.04, 0.045, 0.042], [0.0, 0.0, 0.0]))
    assert not res["pass"] and any("prefill gain" in x for x in res["fail_reasons"])


def test_perf_gates_fail_ci_not_positive():
    res = r.evaluate_perf_gates(_pairs([0.30, -0.15, 0.10], [0.0, 0.0, 0.0]))
    assert res["prefill_gain"]["mean"] >= 0.05
    assert not res["pass"] and any("CI95" in x for x in res["fail_reasons"])


def test_perf_gates_fail_decode_regression():
    res = r.evaluate_perf_gates(_pairs([0.08, 0.09, 0.085], [0.03, 0.025, 0.035]))
    assert not res["pass"] and any("decode regression" in x for x in res["fail_reasons"])


def test_perf_gates_empty():
    assert not r.evaluate_perf_gates([])["pass"]


def test_early_stop():
    assert r.early_stop_first_block(_pairs([-0.06], [0.0]))
    assert not r.early_stop_first_block(_pairs([-0.04], [0.0]))
    pairs = _pairs([-0.10, 0.10], [0.0, 0.0])
    assert r.early_stop_first_block(pairs, "c0") and not r.early_stop_first_block(pairs, "c1")


# ======================================================================================= bench parsing
BENCH_JSON = json.dumps([
    {"n_prompt": 2048, "n_gen": 0, "n_ubatch": 512, "avg_ts": 3100.5, "samples_ts": [3100, 3101, 3100.5], "act_type": "bf16"},
    {"n_prompt": 0, "n_gen": 256, "n_ubatch": 512, "avg_ts": 61.25, "samples_ts": [61, 61.5, 61.25], "act_type": "bf16"},
])


def test_parse_bench_json():
    out = r.parse_bench_json("main: loading...\n" + BENCH_JSON + "\n")
    assert out["prefill_ts"] == 3100.5 and out["decode_ts"] == 61.25
    assert out["act_type_field"] == "bf16" and len(out["prefill_samples_ts"]) == 3


def test_parse_bench_json_invalid():
    with pytest.raises(r.RunnerAbort):
        r.parse_bench_json("no json here")
    bad = json.loads(BENCH_JSON)
    bad[1]["avg_ts"] = float("nan")
    with pytest.raises(r.RunnerAbort):
        r.parse_bench_json(json.dumps(bad))
    with pytest.raises(r.RunnerAbort):
        r.parse_bench_json(json.dumps(bad[:1]))


def test_bench_cmds_per_identity():
    cfg = r.config_from_args(r.parse_args([]))
    cell = r.Cell(8192, 256, 4, 128)
    a = r.bench_cmd(cfg, "cand_f32", cell)
    b = r.bench_cmd(cfg, "cand_bf16", cell)
    ref = r.bench_cmd(cfg, "ref_v14", cell)
    assert a[0] == b[0] == str(cfg.cand_bin) and ref[0] == str(cfg.ref_bin)
    assert "-at" not in a and "--act-type" not in a and "-at" not in ref
    assert b[-2:] == ["-at", "bf16"]
    for flag, val in (("-p", "8192"), ("-n", "256"), ("-ub", "128"), ("-np", "4"), ("-o", "json")):
        assert a[a.index(flag) + 1] == val
    assert r.run_env(cfg)["HIP_VISIBLE_DEVICES"] == "0"


def test_probe_cmd_case_args_last():
    cfg = r.config_from_args(r.parse_args(["--lora", "/tmp/l.gguf"]))
    cases = {c.name: c for c in r.fallback_cases(cfg.lora, cfg.moe_cache_args)}
    cmd = r.probe_cmd(cfg, cases["cpu_layer"])
    assert cmd[-2:] == ["-ngl", "0"] and "--act-type" in cmd
    assert r.probe_cmd(cfg, cases["eval_callback"])[0].endswith("llama-eval-callback")
    assert str(cfg.unsupported_arch_model) in r.probe_cmd(cfg, cases["unsupported_arch"])
    assert r.probe_cmd(cfg, cases["moe_cache"])[-2:] == ["--moe-cache-mib", "1024"]


# =========================================================================================== manifest/CLI
def test_read_git_rev_real_repo():
    info = r.read_git_rev(ROOT)
    assert set(info) == {"repo", "ref", "rev"}
    if info["rev"] is not None:
        assert len(info["rev"]) == 40


def test_read_git_rev_fake_repo(tmp_path):
    g = tmp_path / "repo" / ".git"
    (g / "refs" / "heads").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n")
    (g / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    assert r.read_git_rev(tmp_path / "repo") == {"repo": str((tmp_path / "repo").resolve()), "ref": "refs/heads/main", "rev": "a" * 40}
    (g / "refs" / "heads" / "main").unlink()
    (g / "packed-refs").write_text("# pack\n" + "b" * 40 + " refs/heads/main\n")
    assert r.read_git_rev(tmp_path / "repo")["rev"] == "b" * 40


def test_manifest_records_identities(tmp_path):
    binf = tmp_path / "llama-bench"
    binf.write_bytes(b"abc")
    cfg = r.config_from_args(r.parse_args(["--cand-bin", str(binf), "--ref-bin", str(tmp_path / "missing")]))
    m = r.build_manifest(cfg, hash_bins=True, hash_libs=False, hash_models=False)
    assert set(m["identities"]) == {"ref_v14", "cand_f32", "cand_bf16"}
    assert m["identities"]["cand_bf16"]["binary"]["sha256"] == \
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert m["identities"]["ref_v14"]["binary"]["exists"] is False


def test_self_test_passes():
    assert r.self_test()["pass"]


def _run_cli(*args):
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
    return subprocess.run([sys.executable, str(RUNNER), *args], capture_output=True, text=True, env=env, timeout=120)


def test_cli_dry_run_emits_plan_json(tmp_path):
    out = tmp_path / "receipt.json"
    p = _run_cli("--dry-run", "--out", str(out))
    assert p.returncode == 0, p.stderr
    plan = json.loads(p.stdout)
    assert plan["task_id"] == r.TASK_ID and plan["mode"] == "plan"
    assert plan["abba"]["balanced"] and plan["abba"]["order"] == ["A", "B", "B", "A"]
    assert len(plan["launches"]) == 72
    assert plan["gates"]["kl_mean_nats_max"] == 0.005 and plan["gates"]["prefill_gain_min"] == 0.05
    assert {c["case"] for c in plan["fallback_matrix"]} == set(REASONS)
    assert set(plan["manifest"]["identities"]) == {"ref_v14", "cand_f32", "cand_bf16"}
    assert all(cmd["cmd"][:2] == ["taskset", "-c"] for cmd in plan["launches"])
    assert not out.exists()  # dry run writes nothing


def test_cli_self_test():
    p = _run_cli("--self-test")
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(p.stdout)["pass"] is True


def test_cli_kl_only(tmp_path):
    a = np.random.default_rng(3).standard_normal((20, 64)).astype(np.float32)
    np.save(tmp_path / "a.npy", a)
    b = a.copy()
    b[7, 0] = np.nan
    np.save(tmp_path / "b.npy", b)
    p = _run_cli("--kl-only", "--kl-f32", str(tmp_path / "a.npy"), "--kl-bf16", str(tmp_path / "a.npy"))
    assert p.returncode == 0 and json.loads(p.stdout)["kl"]["passed"] is True
    p = _run_cli("--kl-only", "--kl-f32", str(tmp_path / "a.npy"), "--kl-bf16", str(tmp_path / "b.npy"))
    assert p.returncode == 3 and json.loads(p.stdout)["kl"] == "breach"
