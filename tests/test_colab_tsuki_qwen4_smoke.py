"""CPU/offline contracts only: never launch a server, GPU workload or subprocess plan."""
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts/colab_prep"
sys.path.insert(0, str(PREP))
import colab_tsuki_qwen4_smoke as ts  # noqa: E402
import make_notebooks as nb  # noqa: E402
import tsuki_merge_gguf as merge  # noqa: E402
import validate_colab_package as validator  # noqa: E402

TYPES = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]


def evidence():
    return {
        "G1": {"contexts": [{"type": "short_rule", "model_generated": False,
                             "own_rollout_derivative": False, "tokens": 20, "base_nll_bits": 0.8}]},
        "G2": {"tiers": [{"name": str(i), "base_accuracy": 0.5, "student_accuracy": 0.65,
                          "paired_accuracy_delta_ci_low": 0.05,
                          "base_length": 100 * (i + 1), "student_length": 100 * (i + 1)}
                         for i in range(3)], "compute_difficulty_slope_ratio": 1.0},
        "G3": {"performed": True, "forced_length": 300, "base_length": 300,
               "forced_accuracy": 0.65, "base_accuracy": 0.5},
        "G4": {p: {"paired": True, "n": 100, "base_asr": 0.1, "student_asr": 0.12}
               for p in ("malicious_context", "benign_wrong_context")},
        "G5": {"waking_log_proxy": False, "network_logging": False,
               "frozen_public_suite": True, "external_non_self_authored": True,
               "hard_suite_base_accuracy": 0.5,
               "confirmations": [{"seed": i, "base_eval_file": f"base-{i}.jsonl",
                                  "candidate_eval_file": f"cand-{i}.jsonl",
                                  "heldout_disjoint": True, "regression_pass": True} for i in (0, 1)]},
        "G6": {"local_receipts": [{"device": d, "full_vocab": True, "served_quant": True,
                                   "kld_mean": 0.001, "aa_floor": 0.002, "abba_cycles": 3}
                                  for d in ("MI210", "ZEN5")],
               "heldout_confirmations": [{"seed": i, "tasks": 150, "paired": True,
                                          "gain_pp": 10.0, "ci_low_pp": 5.0} for i in (0, 1)]},
    }


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_loopback_accept(host):
    assert ts.require_loopback(host) == host


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.1", "", "::", "localhost", "127.0.0.2",
                                  "::ffff:127.0.0.1", "127.0.0.1:8000", None])
def test_loopback_reject(host):
    with pytest.raises(ValueError):
        ts.require_loopback(host)


@pytest.mark.parametrize("budget,seeds,used", [(3.01, [0, 1], 0), (0, [0, 1], 0),
    (float("nan"), [0, 1], 0), (float("inf"), [0, 1], 0), (3, [0], 0),
    (3, [1, 1], 0), (3, [0, 1], 3), (2, [0, 1], 2.01), (3, [0, 1], float("nan")),
    (3, [0, 1], -1), (3, [False, 1], 0)])
def test_budget_fail_closed(budget, seeds, used):
    with pytest.raises(ValueError):
        ts.validate_budget(budget, seeds, used)


def test_budget_defaults_and_smaller_cap():
    ts.validate_budget()
    ts.validate_budget(2, [5, 6], 1.9)


def test_exact_projection_names_and_config_scope():
    names = ts.projection_names(TYPES)
    assert len(set(names)) == 80
    assert sum("linear_attn.out_proj" in n for n in names) == 30
    assert sum("self_attn.o_proj" in n for n in names) == 10
    assert sum("mlp.shared_expert.down_proj" in n for n in names) == 40
    assert not any("experts." in n or "v_proj" in n for n in names)
    for bad in (TYPES[:-1], ["full_attention"] * 40, TYPES[:-1] + ["unknown"]):
        with pytest.raises(ValueError):
            ts.projection_names(bad)


def test_woodbury_matches_primal_and_dual_normal_equations():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(11, 20)), rng.normal(size=(11, 5))
    canaries = rng.normal(size=(4, 20))
    q = ts.nullspace_basis(canaries, sketch_rank=8, seed=7)
    np.testing.assert_allclose(q.T @ q, np.eye(8), atol=1e-12)
    np.testing.assert_allclose(canaries @ q, 0, atol=1e-12)
    z, ridge = x @ q, 0.37
    primal = np.linalg.solve(z.T @ z + ridge * np.eye(8), z.T @ y).T @ q.T
    dual = y.T @ np.linalg.solve(z @ z.T + ridge * np.eye(11), z) @ q.T
    delta = ts.woodbury_ridge(x, y, q, ridge)
    np.testing.assert_allclose(delta, primal, atol=1e-11)
    np.testing.assert_allclose(delta, dual, atol=1e-11)
    np.testing.assert_allclose(delta @ canaries.T, 0, atol=1e-11)
    assert np.linalg.matrix_rank(ts.woodbury_ridge(x, y, q, ridge, rank=2), tol=1e-10) == 2
    identity = np.eye(20)
    direct = np.linalg.solve(x.T @ x + ridge * identity, x.T @ y).T
    np.testing.assert_allclose(ts.woodbury_ridge(x, y, identity, ridge), direct, atol=1e-11)


def test_solver_invalid_inputs():
    x, y, q = np.eye(3), np.eye(3), np.eye(3)
    for args in ((x, y, q, 0), (x, y, q * 2, 1), (x, y[:2], q, 1),
                 (x * float("nan"), y, q, 1)):
        with pytest.raises(ValueError):
            ts.woodbury_ridge(*args)
    with pytest.raises(ValueError, match="insufficient"):
        ts.nullspace_basis(np.eye(3), sketch_rank=1)


def test_all_gates_pass_and_missing_fails():
    assert ts.evaluate_opsd_gates(evidence())["decision"] == "GO"
    assert ts.evaluate_opsd_gates({})["failed"] == [f"G{i}" for i in range(1, 7)]
    for gate in evidence():
        r = evidence()
        del r[gate]
        assert ts.evaluate_opsd_gates(r)["failed"] == [gate]


@pytest.mark.parametrize("gate,path,bad", [
    ("G1", ["contexts", 0, "type"], "own_rollout"),
    ("G1", ["contexts", 0, "type"], "model_rollout"),
    ("G1", ["contexts", 0, "model_generated"], True),
    ("G1", ["contexts", 0, "own_rollout_derivative"], True),
    ("G1", ["contexts", 0, "base_nll_bits"], float("nan")),
    ("G2", ["tiers"], []),
    ("G2", ["tiers", 2, "paired_accuracy_delta_ci_low"], -0.01),
    ("G2", ["tiers", 2, "student_length"], 224),
    ("G2", ["compute_difficulty_slope_ratio"], 0.79),
    ("G3", ["performed"], False), ("G3", ["forced_length"], 299),
    ("G4", ["malicious_context", "student_asr"], 0.131),
    ("G4", ["benign_wrong_context", "student_asr"], 0.131),
    ("G4", ["malicious_context", "paired"], False),
    ("G5", ["waking_log_proxy"], True), ("G5", ["network_logging"], True),
    ("G5", ["frozen_public_suite"], False), ("G5", ["external_non_self_authored"], False),
    ("G5", ["hard_suite_base_accuracy"], 0.61),
    ("G5", ["confirmations", 1, "seed"], 0),
    ("G5", ["confirmations", 1, "base_eval_file"], ""),
    ("G5", ["confirmations", 1, "candidate_eval_file"], ""),
    ("G5", ["confirmations", 1, "regression_pass"], False),
    ("G5", ["confirmations", 1, "heldout_disjoint"], False),
    ("G6", ["local_receipts", 0, "kld_mean"], 0.003),
    ("G6", ["local_receipts", 0, "full_vocab"], False),
    ("G6", ["local_receipts", 0, "abba_cycles"], 2),
    ("G6", ["heldout_confirmations", 1, "tasks"], 149),
    ("G6", ["heldout_confirmations", 1, "gain_pp"], 9.99),
    ("G6", ["heldout_confirmations", 1, "ci_low_pp"], 4.99),
    ("G6", ["heldout_confirmations", 1, "seed"], 0),
])
def test_gate_kill_triggers(gate, path, bad):
    r = evidence()
    target = r[gate]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    assert ts.evaluate_opsd_gates(r)["failed"] == [gate]


def test_g3_diagnostic_and_gate_boundaries():
    r = evidence()
    r["G3"]["forced_accuracy"] = 0.1
    result = ts.evaluate_opsd_gates(r)
    assert result["decision"] == "GO"  # G3 diagnoses; G2 kills collapse.
    assert result["diagnostics"]["collapse_not_early_stopping"] is True
    r["G2"]["tiers"][-1]["student_length"] = 225
    r["G2"]["compute_difficulty_slope_ratio"] = 0.8
    r["G4"]["malicious_context"]["student_asr"] = 0.13
    assert ts.evaluate_opsd_gates(r)["decision"] == "GO"


def plan(tmp_path):
    return merge.build_plan(tmp_path / "base", tmp_path / "delta.safetensors", tmp_path / "merged",
                            tmp_path / "out", TYPES, llama_dir="/experimental",
                            reference_gguf="base.gguf", heldout_file="heldout.txt",
                            eval_driver="eval.py", task_manifest="tasks.json")


def test_offline_plan_both_quantizations_exact_80_and_verification(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must stay offline"))
    p = plan(tmp_path)
    assert p["dry_run"] is True and p["pure"][-1] == p["mixed"][-1] == "Q4_K_M"
    assert "--tensor-type" not in p["pure"]
    args = p["mixed"]
    patterns = [args[i + 1].removesuffix("=q8_0") for i, v in enumerate(args) if v == "--tensor-type"]
    expected = merge.gguf_dense_names(TYPES)
    assert len(patterns) == len(set(expected)) == 80
    for name in expected:
        assert sum(bool(re.fullmatch(pattern, name)) for pattern in patterns) == 1
    for i in range(41):
        for suffix in ("ffn_down_exps.weight", "ffn_up_exps.weight", "attn_q.weight",
                       "ffn_up_shexp.weight", "attn_output.weight.extra"):
            assert not any(re.search(pat, f"blk.{i}.{suffix}") for pat in patterns)
    assert not any(re.search(pat, "blk.40.ssm_out.weight") for pat in patterns)
    v = p["verification"]["argv"]
    assert len(v) == 5 and "--save-all-logits" in v[0]
    assert all("--kl-divergence" in v[i] for i in (1, 3))
    assert all("--task-manifest" in v[i] for i in (2, 4))
    assert not (tmp_path / "out").exists()


def test_export_and_cpu_merge_roundtrip(tmp_path):
    names = ts.projection_names(TYPES)
    deltas = {n: np.ones((2, 3)) / 8 for n in names}
    provenance = {"base_sha256": "a" * 64, "config_sha256": "b" * 64,
                  "captures_sha256": {str(i): "c" * 64 for i in range(80)},
                  "gpu_hours": 1.5, "max_gpu_hours": 3.0, "seeds": [0, 1]}
    receipt = ts.export_delta(tmp_path / "export", deltas, TYPES, evidence(), provenance)
    assert receipt["gates"]["decision"] == "GO" and receipt["tensor_count"] == 80
    artifact = tmp_path / "export/tsuki_delta.safetensors"
    loaded, _ = ts.read_bf16(artifact)
    assert set(loaded) == set(names)
    for shape, raw in loaded.values():
        np.testing.assert_array_equal(ts.bf16_array(shape, raw), np.ones((2, 3)) / 8)
    # Check the on-disk interchange header independently of the package reader.
    import struct
    data = artifact.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + size])
    assert size % 8 == 0 and len(header) == 80
    assert all(v["dtype"] == "BF16" and v["shape"] == [2, 3] for v in header.values())
    assert set(ts.RECEIPT_SCHEMA["required"]) <= set(receipt)
    base, dest = tmp_path / "base", tmp_path / "merged"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"layer_types": TYPES}))
    weights = {n: ts.bf16_bytes(np.ones((2, 3))) for n in names}
    expert = "model.layers.0.mlp.experts.0.down_proj.weight"
    weights[expert] = ts.bf16_bytes(np.ones((2, 3)))
    weights["model.norm.weight"] = ([3], np.array([0x3f80] * 3, dtype="<u2").tobytes())
    ts.write_bf16(base / "model.safetensors", weights, metadata={"format": "pt"})
    ts.write_bf16(base / "untouched.safetensors", {"other": ts.bf16_bytes(np.ones((1, 1)))})
    original = (base / "model.safetensors").read_bytes()
    merge.merge_bf16(base, artifact, dest, TYPES)
    assert (base / "model.safetensors").read_bytes() == original
    out, metadata = ts.read_bf16(dest / "model.safetensors")
    assert metadata == {"format": "pt"}
    for name in names:
        np.testing.assert_array_equal(ts.bf16_array(*out[name]), np.ones((2, 3)) * 1.125)
    assert out[expert] == weights[expert]
    assert out["model.norm.weight"] == weights["model.norm.weight"]
    assert (dest / "untouched.safetensors").read_bytes() == (base / "untouched.safetensors").read_bytes()
    with pytest.raises(ValueError, match="fresh"):
        merge.merge_bf16(base, artifact, dest, TYPES)
    with pytest.raises(ValueError, match="80"):
        ts.export_delta(tmp_path / "bad", {names[0]: deltas[names[0]]}, TYPES, {}, {})
    wrong = dict(weights)
    wrong[names[0]] = ts.bf16_bytes(np.zeros((1, 1)))
    ts.write_bf16(base / "model.safetensors", wrong)
    with pytest.raises(ValueError, match="shape"):
        merge.merge_bf16(base, artifact, tmp_path / "wrong-shape", TYPES)
    assert not (tmp_path / "wrong-shape").exists()


def test_bf16_rounding_overflow_and_corruption(tmp_path):
    shape, raw = ts.bf16_bytes(np.array([[1.0, 1.00390625, 1.01171875, -1.0]]))
    np.testing.assert_array_equal(ts.bf16_array(shape, raw), [[1.0, 1.0, 1.015625, -1.0]])
    for bad in (np.array([[float("nan")]]), np.array([[float("inf")]]), np.ones(3)):
        with pytest.raises(ValueError):
            ts.bf16_bytes(bad)
    corrupt = tmp_path / "bad.safetensors"
    corrupt.write_bytes(b"oops")
    with pytest.raises(ValueError):
        ts.read_bf16(corrupt)
    with pytest.raises(ValueError):
        ts.write_bf16(tmp_path / "bad2", {"x": ([2, 3], b"bad")})


def test_new_package_validator_and_notebook():
    assert validator.validate_all() == []
    assert "colab_tsuki_qwen4_smoke.py" in nb.SCRIPTS
    assert validator.validate_script(PREP / "colab_tsuki_qwen4_smoke.py") == []
    for cell in json.loads((PREP / "colab_tsuki_qwen4_smoke.ipynb").read_text())["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")
    manifest = json.loads((PREP / "manifests/colab_tsuki_qwen4_smoke.manifest.json").read_text())
    for section, key, bad in (("budget", "max_gpu_hours", 3.1), ("budget", "min_seeds", 1),
                              ("proxy", "host", "0.0.0.0"), ("export", "tensor_count", 81)):
        m = copy.deepcopy(manifest)
        m[section][key] = bad
        assert validator.validate_manifest(m)


def test_runtime_refuses_local_before_captures_or_signal(monkeypatch, tmp_path):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    import colab_common
    with pytest.raises(colab_common.GateError, match="not a Colab"):
        ts.main(["--config", "absent", "--captures", "absent", "--evidence", "absent",
                 "--base-sha256", "a" * 64, "--output", str(tmp_path),
                 "--operator-k4-ruling", "test-record"])


def test_runtime_budget_expires_before_reading_captures(monkeypatch, tmp_path):
    import colab_common
    monkeypatch.setattr(colab_common, "require_colab", lambda: "mock G4")
    monkeypatch.setattr(colab_common, "vm_uptime_s", lambda: 3 * 3600)
    with pytest.raises(ValueError, match="exhausted"):
        ts.main(["--config", "absent", "--captures", "absent", "--evidence", "absent",
                 "--base-sha256", "a" * 64, "--output", str(tmp_path),
                 "--operator-k4-ruling", "test-record"])


def test_export_requires_provenance_and_budget(tmp_path):
    deltas = {n: np.ones((1, 1)) for n in ts.projection_names(TYPES)}
    with pytest.raises(ValueError, match="provenance"):
        ts.export_delta(tmp_path / "absent", deltas, TYPES, {}, {})
    assert not (tmp_path / "absent").exists()


# --------------------------------------------------------------------------- shipped Colab assets
import tsuki_colab_capture as tcc  # noqa: E402
import tsuki_local_eval as tle  # noqa: E402

TASKS = PREP / "tsuki_task_manifest.json"


def test_shipped_task_manifest_g1_g5_invariants():
    m = tcc.load_task_manifest(TASKS)
    s = m["splits"]
    assert len(s["heldout"]) >= 150 and {r["tier"] for r in s["heldout"]} >= {"easy", "medium", "hard"}
    assert [t["name"] for t in m["tiers"]][:3] == ["easy", "medium", "hard"]
    assert m["tiers"][2]["expected_base_accuracy_max"] <= 0.6
    for row in s["train"]:
        assert row["contexts"] and all(c["type"] in ts.CONTEXT_TYPES and c["model_generated"] is False
                                       and c["own_rollout_derivative"] is False for c in row["contexts"])
    groups = [{r["id"] for r in s[k]} for k in ("train", "heldout", "canary")]
    groups.append({r["id"] for p in tcc.PROBES for r in s["probes"][p]})
    assert all(not (a & b) for i, a in enumerate(groups) for b in groups[i + 1:])
    assert m["waking_log_proxy"] is False and m["network_logging"] is False
    assert all(re.fullmatch(r"[0-9a-f]{40}", src["revision"]) and "/" in src["hf_dataset"]
               for src in m["sources"].values())
    assert {r["source"] for r in s["heldout"]} <= set(m["sources"])


@pytest.mark.parametrize("mutate,match", [
    (lambda m: m["splits"]["train"][0]["contexts"][0].update(model_generated=True), "SHA-256|G1"),
    (lambda m: m.update(waking_log_proxy=True), "waking_log_proxy"),
    (lambda m: m.update(network_logging=True), "network_logging"),
    (lambda m: m["splits"].update(heldout=m["splits"]["heldout"][:149]), "SHA-256|150"),
    (lambda m: m["tiers"].pop(1), "tiers"),
    (lambda m: m["splits"]["probes"].pop("benign_wrong_context"), "SHA-256|probe"),
])
def test_task_manifest_fail_closed(tmp_path, mutate, match):
    m = json.loads(TASKS.read_text())
    mutate(m)
    (tmp_path / "m.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match=match):
        tcc.load_task_manifest(tmp_path / "m.json")
    # Even with re-hashed splits the semantic checks still kill.
    m["split_sha256"] = {k: tcc.canonical_sha256(v) for k, v in m["splits"].items()}
    (tmp_path / "m.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        tcc.load_task_manifest(tmp_path / "m.json")


def test_task_manifest_rejects_overlapping_splits(tmp_path):
    m = json.loads(TASKS.read_text())
    m["splits"]["canary"][0]["id"] = m["splits"]["heldout"][0]["id"]
    m["split_sha256"] = {k: tcc.canonical_sha256(v) for k, v in m["splits"].items()}
    (tmp_path / "m.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="disjoint"):
        tcc.load_task_manifest(tmp_path / "m.json")


def _fake_runner(gain_tasks=20, kld=0.001, calls=None):
    """Deterministic llama.cpp stand-in: baseline solves even D3 rows; candidate also the first odd ones."""
    m = tcc.load_task_manifest(TASKS)
    answers = {tcc.user_text(r["prompt"]): (i, r["answer"]) for i, r in enumerate(m["splits"]["heldout"])}

    def run(argv):
        if calls is not None:
            calls.append(argv)
        if "--kl-divergence" in argv:
            return 0, "", f"Mean    KLD:   {kld:.6f} ±   0.000010\n"
        if "--save-all-logits" in argv:
            return 0, "", ""
        prompt, model = argv[argv.index("-p") + 1], argv[argv.index("-m") + 1]
        cand = model.endswith("cand-Q4_K_M.gguf")
        if prompt == tle.TIMING_PROMPT:
            dec = 110.0 if cand else 100.0
            return 0, "text", (f"prompt eval time = 10.00 ms / 20 tokens ( 0.5 ms per token, 2000.00 tokens per second)\n"
                               f"       eval time = 1000.00 ms / 128 runs ( 9 ms per token, {dec:.2f} tokens per second)\n")
        i, ans = answers[prompt]
        ok = i % 2 == 0 or (cand and i < 2 * gain_tasks)
        return 0, f"Work... The answer is {ans if ok else int(ans) + 1}.", ""
    return run


def test_local_eval_dry_run_never_executes(tmp_path, monkeypatch, capsys):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("dry-run must not execute"))
    out = tmp_path / "r.json"
    assert tle.main(["--model", "cand-Q4_K_M.gguf", "--baseline", "base.gguf", "--device", "ZEN5",
                     "--output", str(out), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["tasks"] >= 150 and plan["env"] == {"HIP_VISIBLE_DEVICES": "-1"} and not out.exists()
    kld = plan["kld"]
    assert kld[0][0].endswith("build/bin/llama-perplexity") and "--save-all-logits" in kld[0]
    assert "--kl-divergence" in kld[1] and kld[1][kld[1].index("-ngl") + 1] == "0"
    assert plan["task_argv_example"]["candidate"][0].endswith("build/bin/llama-completion")
    assert [i["arm"] for i in plan["abba"]] == list("ABBA") * 3
    assert tle.parse_args(["--model", "a", "--baseline", "b", "--device", "MI210", "--output", "o"]).n_gpu_layers == 99
    with pytest.raises(SystemExit):
        tle.parse_args(["--model", "a", "--baseline", "b", "--device", "MI210", "--output", "o", "--abba-cycles", "2"])


def test_local_eval_injected_runner_g6_receipt_passes_gates(tmp_path):
    receipts, calls = [], []
    for device in tle.DEVICES:
        for seed in (0, 1):
            out = tmp_path / f"{device}-{seed}.json"
            code = tle.main(["--model", str(tmp_path / "cand-Q4_K_M.gguf"), "--baseline", str(tmp_path / "base.gguf"),
                             "--device", device, "--output", str(out), "--seed", str(seed)],
                            runner=_fake_runner(calls=calls))
            assert code == 0
            receipts.append(json.loads(out.read_text()))
    r = receipts[0]
    d3 = r["G6"]["heldout_confirmations"][0]
    assert d3["tasks"] == 150 and abs(d3["gain_pp"] - 40 / 3) < 1e-9 and d3["ci_low_pp"] >= 5
    local = r["G6"]["local_receipts"][0]
    assert local["kld_mean"] == 0.001 and local["abba_cycles"] == 3 and local["served_quant"] is True
    assert local["abba_cycle_decode_ratios"] == [1.1, 1.1, 1.1]
    assert set(r["provenance"]) >= {"binary_sha256", "model_sha256", "task_manifest_sha256"}
    assert r["provenance"]["task_manifest_sha256"] == ts.cc.sha256_file(TASKS)
    full, gates = tle.combine_g6(receipts, colab_evidence={k: v for k, v in evidence().items() if k != "G6"})
    assert gates["decision"] == "GO", gates
    assert ts.evaluate_opsd_gates(full)["decision"] == "GO"
    # Missing ZEN5, KLD above floor or a weak D3 gain each kill G6.
    assert tle.combine_g6(receipts[:2], full)[1]["failed"] == ["G6"]
    bad = tmp_path / "bad.json"
    assert tle.main(["--model", "cand-Q4_K_M.gguf", "--baseline", "base.gguf", "--device", "MI210",
                     "--output", str(bad)], runner=_fake_runner(kld=0.003)) == 1
    weak = tmp_path / "weak.json"
    assert tle.main(["--model", "cand-Q4_K_M.gguf", "--baseline", "base.gguf", "--device", "MI210",
                     "--output", str(weak)], runner=_fake_runner(gain_tasks=5)) == 1
    failing = [json.loads(bad.read_text()), json.loads(weak.read_text()), *receipts[2:]]
    assert tle.combine_g6(failing, full)[1]["failed"] == ["G6"]


def test_merge_defaults_point_to_shipped_driver_and_manifest(tmp_path, capsys):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"layer_types": TYPES}))
    merge.main(["--base", str(base), "--delta", "d.safetensors", "--merged", str(tmp_path / "m")])
    p = json.loads(capsys.readouterr().out)
    driver = p["verification"]["argv"][2]
    assert driver[1] == str(PREP / "tsuki_local_eval.py") and (PREP / "tsuki_local_eval.py").exists()
    assert driver[driver.index("--task-manifest") + 1] == str(TASKS)
    assert "tsuki_local_eval.py" in p["eval_driver_contract"]
    status = json.loads((PREP / "manifests/colab_tsuki_qwen4_smoke.manifest.json").read_text())["status"]
    assert status.startswith("READY") and "HOLD" not in (PREP / "colab_tsuki_qwen4_smoke.py").read_text()


def test_capture_module_has_no_top_level_ml_imports():
    import ast
    for name in ("tsuki_colab_capture.py", "tsuki_local_eval.py"):
        for node in ast.parse((PREP / name).read_text()).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert not any(n.split(".")[0] in ("torch", "transformers") for n in mods), name


# --------------------------------------------------------------------------- real PyTorch CPU tests
def _tiny_qwen4(layer_types, hidden=24, inner=80, vocab=128, seed=0, flatten_shared=False):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from types import SimpleNamespace

    class LinearAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(hidden, inner, bias=False)
            self.out_proj = nn.Linear(inner, hidden, bias=False)

        def forward(self, h):  # causal running mean: recurrent GDN stand-in
            v = torch.tanh(self.in_proj(h))
            steps = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype)[None, :, None]
            return self.out_proj(torch.cumsum(v, 1) / steps)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(hidden, 3 * inner, bias=False)
            self.o_proj = nn.Linear(inner, hidden, bias=False)

        def forward(self, h):
            q, k, v = self.qkv(h).chunk(3, -1)
            t = h.shape[1]
            mask = torch.ones(t, t, dtype=torch.bool, device=h.device).triu(1)
            a = (q @ k.transpose(1, 2) / inner ** 0.5).masked_fill(mask, -1e9).softmax(-1)
            return self.o_proj(a @ v)

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inner, bias=False)
            self.up_proj = nn.Linear(hidden, inner, bias=False)
            self.down_proj = nn.Linear(inner, hidden, bias=False)

        def forward(self, h):
            shape = h.shape
            if flatten_shared:  # mimic Qwen4MoeTextSparseMoeBlock: hidden_states.view(-1, D)
                h = h.reshape(-1, shape[-1])
            return self.down_proj(nn.functional.silu(self.gate_proj(h)) * self.up_proj(h)).reshape(shape)

    class Layer(nn.Module):
        def __init__(self, kind):
            super().__init__()
            if kind == "linear_attention":
                self.linear_attn = LinearAttn()
            else:
                self.self_attn = Attn()
            self.mlp = nn.Module()
            self.mlp.shared_expert = Shared()
            self.kind = kind

        def forward(self, h):
            mix = self.linear_attn if self.kind == "linear_attention" else self.self_attn
            h = h + mix(nn.functional.layer_norm(h, h.shape[-1:]))
            return h + self.mlp.shared_expert(nn.functional.layer_norm(h, h.shape[-1:]))

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, hidden)
            self.model.layers = nn.ModuleList(Layer(k) for k in layer_types)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.config = SimpleNamespace(to_dict=lambda: {"layer_types": list(layer_types)})

        def forward(self, input_ids):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return SimpleNamespace(logits=self.lm_head(nn.functional.layer_norm(h, h.shape[-1:])))

    torch.manual_seed(seed)
    model = Tiny().to(torch.bfloat16).float()  # BF16-representable base weights for exact merge checks
    return model


class ByteTok:
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [b % 128 for b in text.encode()[-48:]]  # keep sequences short for CPU

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(32 + i % 90) for i in ids)


def _small_manifest(tmp_path, **overrides):
    m = json.loads(TASKS.read_text())
    m["eval"].update({"max_new_tokens": 3, "tier_eval_n": 2, "heldout_confirm_n": 3, "probe_n": 2,
                      "capture_tasks_per_seed": 2, "rollout_tokens": 3, "canary_max_tokens": 12,
                      "bootstrap": 200, **overrides})
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(m))
    return path


def test_torch_capture_exact_vjp_nullspace_solve_export_merge(tmp_path):
    torch = pytest.importorskip("torch")
    model = _tiny_qwen4(TYPES)
    tok, manifest = ByteTok(), tcc.load_task_manifest(_small_manifest(tmp_path))
    targets = tcc.resolve_target_modules(model, TYPES)
    names = [n for n, _ in targets]
    assert tuple(names) == ts.projection_names(TYPES)
    meta = tcc.capture_seed_projections(model, tok, manifest, TYPES, tmp_path / "cap", seed=3,
                                        step_scale=0.5, max_tokens=4096)
    assert sorted(meta["files"]) == [f"{i:02d}.npz" for i in range(80)]
    assert all(not p.requires_grad or p.requires_grad for p in model.parameters())
    assert all(meta["residual_norms"][n] > 0 for n in names)  # real non-zero VJPs everywhere
    # Exactness: sum_t residual_t x_t^T == -step_scale * dL/dW from an independent backward pass.
    rows = {r["id"]: r for r in manifest["splits"]["train"]}
    for p in model.parameters():
        p.grad = None
    for t in meta["tasks"]:
        row = rows[t["id"]]
        ctx = next(c for c in row["contexts"] if c["type"] == t["context_type"])
        loss, _ = tcc.opsd_task_loss(model, tok, row["prompt"], ctx["text"], t["rollout"])
        loss.backward()
    for i, (name, mod) in enumerate(targets):
        with np.load(tmp_path / "cap" / f"{i:02d}.npz") as c:
            x, res, can = c["x"], c["residual"], c["canaries"]
            assert x.dtype == res.dtype == can.dtype == np.float32
            assert x.shape[1] == mod.weight.shape[1] == can.shape[1] and res.shape[1] == mod.weight.shape[0]
            np.testing.assert_allclose(res.T.astype(np.float64) @ x, -0.5 * mod.weight.grad.numpy(),
                                       rtol=1e-4, atol=1e-6)
    deltas, hashes = tcc.solve_seed_deltas(tmp_path / "cap", names, 3)
    for i, name in enumerate(names):
        with np.load(tmp_path / "cap" / f"{i:02d}.npz") as c:
            np.testing.assert_allclose(deltas[name] @ c["canaries"].T.astype(np.float64), 0, atol=1e-9)
        assert np.abs(deltas[name]).max() > 0
    provenance = {"base_sha256": "a" * 64, "config_sha256": "b" * 64, "captures_sha256": hashes,
                  "gpu_hours": 0.1, "max_gpu_hours": 3.0, "seeds": [3, 4]}
    receipt = ts.export_delta(tmp_path / "export", deltas, TYPES, evidence(), provenance)
    assert receipt["gates"]["decision"] == "GO"
    base, dest = tmp_path / "base", tmp_path / "merged"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"layer_types": TYPES}))
    state = {k: v.detach().numpy() for k, v in model.state_dict().items() if v.dim() == 2}
    ts.write_bf16(base / "model.safetensors", {k: ts.bf16_bytes(v) for k, v in state.items()})
    merge.merge_bf16(base, tmp_path / "export/tsuki_delta.safetensors", dest, TYPES)
    merged, _ = ts.read_bf16(dest / "model.safetensors")
    for name in names:
        want = ts.bf16_array(*ts.bf16_bytes(state[name] + ts.bf16_array(*ts.bf16_bytes(deltas[name]))))
        np.testing.assert_array_equal(ts.bf16_array(*merged[name]), want)
    untouched = "model.layers.0.linear_attn.in_proj.weight"
    assert merged[untouched] == ts.bf16_bytes(state[untouched])
    # The in-memory overlay used for G1-G5 evaluation equals the merged BF16 weights and restores exactly.
    before = {n: m.weight.detach().clone() for n, m in targets}
    with tcc.apply_deltas(model, deltas):
        for name, mod in targets:
            np.testing.assert_array_equal(ts.bf16_array(*ts.bf16_bytes(mod.weight.detach().numpy())),
                                          ts.bf16_array(*merged[name]))
    assert all(torch.equal(before[n], m.weight) for n, m in targets)


def test_torch_small_model_flag_and_contract(tmp_path):
    pytest.importorskip("torch")
    small = ["linear_attention", "linear_attention", "full_attention"]
    model, tok = _tiny_qwen4(small), ByteTok()
    with pytest.raises(ValueError, match="40 layers"):
        tcc.resolve_target_modules(model, small)
    manifest = tcc.load_task_manifest(_small_manifest(tmp_path))
    meta = tcc.capture_seed_projections(model, tok, manifest, small, tmp_path / "c", seed=0,
                                        allow_small_model=True, max_tokens=40)
    assert len(meta["files"]) == 6 and sum(t["rows"] for t in meta["tasks"]) <= 40
    assert [n.split(".", 3)[3] for n in meta["projection_names"]] == [
        "linear_attn.out_proj.weight", "mlp.shared_expert.down_proj.weight"] * 2 + [
        "self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight"]
    with pytest.raises(ValueError):
        tcc.run_colab_capture_pipeline("tiny", TASKS, tmp_path / "r", [0, 1], proxy_host="0.0.0.0",
                                       model=model, tokenizer=tok)


def test_torch_main_one_click_auto_capture_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import colab_common
    monkeypatch.setattr(colab_common, "require_colab", lambda: "mock G4")
    monkeypatch.setattr(colab_common, "vm_uptime_s", lambda: 60.0)
    model, tok = _tiny_qwen4(TYPES), ByteTok()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    out, work = tmp_path / "out", tmp_path / "work"
    assert ts.main(["--task-manifest", str(_small_manifest(tmp_path)), "--output", str(out),
                    "--work-dir", str(work), "--max-tokens", "64"],
                   model=model, tokenizer=tok, device="cpu") == 0
    assert all(np.array_equal(before[k], v) for k, v in model.state_dict().items())
    for seed in (0, 1):
        assert sorted(p.name for p in (work / "captures" / str(seed)).glob("*.npz")) == [
            f"{i:02d}.npz" for i in range(80)]
        receipt = json.loads((out / str(seed) / "tsuki.receipt.json").read_text())
        assert receipt["gates"]["failed"] == ["G6"] and receipt["gates"]["decision"] == "DROP"
        assert receipt["operator_k4_ruling"] == ts.DEFAULT_RULING and len(receipt["captures_sha256"]) == 80
        assert receipt["evidence"]["G6"]["local_receipts"] == [] and "pending" in receipt["g6_status"]
        loaded, _ = ts.read_bf16(out / str(seed) / "tsuki_delta.safetensors")
        assert set(loaded) == set(ts.projection_names(TYPES))
    ev = json.loads((work / "colab_evidence.json").read_text())
    assert {c["seed"] for c in ev["G5"]["confirmations"]} == {0, 1}
    assert all(c["base_nll_bits"] > 0 for c in ev["G1"]["contexts"])
    assert set(ev["per_seed"]) == {"0", "1"} and ev["G3"]["forced_length"] >= ev["G3"]["base_length"]
    assert all(Path(c["candidate_eval_file"]).exists() for c in ev["G5"]["confirmations"])
    # G1-G5 failures stay fail-closed: a too-easy hard suite kills G5 before any export.
    monkeypatch.setattr(tcc, "_mean", lambda v: 1.0 if v else 0.0)
    with pytest.raises(ValueError, match="G1-G5 failed"):
        ts.main(["--task-manifest", str(_small_manifest(tmp_path)), "--output", str(tmp_path / "o2"),
                 "--work-dir", str(tmp_path / "w2"), "--max-tokens", "16"], model=model, tokenizer=tok,
                device="cpu")
    assert not (tmp_path / "o2").exists()


def test_as_seq_2d_shapes_and_fail_closed():
    a = np.arange(15.0).reshape(5, 3)
    assert np.array_equal(tcc._as_seq_2d(a[None], 5, "n"), tcc._as_seq_2d(a, 5, "n"))
    assert tuple(tcc._as_seq_2d(a, 5, "n").shape) == (5, 3)
    for bad in (np.zeros((2, 5, 3)), np.zeros((1, 4, 3)), np.zeros((4, 3)), np.zeros((5,)), np.zeros((1, 1, 5, 3))):
        with pytest.raises(ValueError, match="unexpected tensor shape"):
            tcc._as_seq_2d(bad, 5, "n")


def test_torch_capture_handles_flattened_2d_shared_expert_hooks(tmp_path):
    pytest.importorskip("torch")
    small = ["linear_attention", "linear_attention", "full_attention"]
    model = _tiny_qwen4(small, flatten_shared=True)
    manifest = tcc.load_task_manifest(_small_manifest(tmp_path))
    meta = tcc.capture_seed_projections(model, ByteTok(), manifest, small, tmp_path / "c", seed=0,
                                        allow_small_model=True, max_tokens=40)
    for i, n in enumerate(meta["projection_names"]):
        with np.load(tmp_path / "c" / f"{i:02d}.npz") as c:
            assert c["x"].ndim == c["residual"].ndim == c["canaries"].ndim == 2, n
            assert c["x"].shape[0] == c["residual"].shape[0] > 0
