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
