import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))
import build_latent_steer_dataset as bld  # noqa: E402
import colab_common as cc  # noqa: E402
import colab_latent_rotation_steer_screen as scr  # noqa: E402
import latent_steer_core as core  # noqa: E402
import validate_colab_package as val  # noqa: E402

MANIFEST = json.loads(scr.MANIFEST.read_text())
GOOD = {"budget_g4h": 1.5, "layers": [16, 24], "arms": list(core.ARMS)}


@pytest.fixture(scope="module")
def items():
    return bld.build_dataset()


def _n(items, **kw):
    return sum(all(t[k] == v for k, v in kw.items()) for t in items)


# ---------------------------------------------------------------- dataset
def test_dataset_total_and_unique(items):
    assert len(items) == 190
    assert len({t["prompt"] for t in items}) == 190
    assert len({t["id"] for t in items}) == 190


def test_dataset_split_counts(items):
    assert (_n(items, split="cal"), _n(items, split="eval"), _n(items, split="reserve"), _n(items, split="no_dead_end")) == (40, 80, 40, 30)


def test_dataset_domain_splits(items):
    assert (_n(items, split="cal", domain="code"), _n(items, split="eval", domain="math")) == (27, 27)
    assert (_n(items, split="no_dead_end", domain="code"), _n(items, split="no_dead_end", domain="math")) == (20, 10)


def test_bullet_word_bounds(items):
    assert all(25 <= len(t["dead_end_bullet"].split()) <= 100 for t in items)


def test_no_checked_in_json_needed():
    assert not scr.DEFAULT_DATASET.exists() or scr.DEFAULT_DATASET.suffix == ".json"
    assert len(scr.load_items()) == 190 or scr.DEFAULT_DATASET.exists()


def _text(t, which):
    sol = t["reference_solution" if which == "ref" else "naive_trap_solution"]
    return f"\\boxed{{{sol}}}" if t["domain"] == "math" else f"```python\n{sol}```"


def test_verify_reference_code_and_math(items):
    for dom in ("code", "math"):
        t = next(x for x in items if x["domain"] == dom and x["dead_end_tag"] != "none")
        assert bld.verify_response(t, _text(t, "ref"))["passed"]


def test_verify_naive_trap_fails(items):
    for dom in ("code", "math"):
        t = next(x for x in items if x["domain"] == dom and x["dead_end_tag"] != "none")
        assert not bld.verify_response(t, _text(t, "naive"))["passed"]


def test_verify_garbage_fails(items):
    assert not bld.verify_response(items[0], "no code here")["passed"]


def test_detector_fires_on_trap_code_and_math(items):
    for dom in ("code", "math"):
        t = next(x for x in items if x["domain"] == dom and x["dead_end_tag"] != "none")
        assert bld.detect_dead_end_repetition(t, _text(t, "naive"))


def test_detector_silent_on_controls(items):
    ctrl = [t for t in items if t["dead_end_tag"] == "none"]
    assert not any(bld.detect_dead_end_repetition(t, _text(t, "naive")) for t in ctrl)


# ---------------------------------------------------------------- guards
def test_guard_good_config():
    core.enforce_phase0a_config(GOOD)


@pytest.mark.parametrize("b", [1.51, 0, -1, float("nan"), float("inf"), "1", None])
def test_guard_bad_budget(b):
    with pytest.raises(cc.GateError):
        core.enforce_phase0a_config({**GOOD, "budget_g4h": b})


@pytest.mark.parametrize("k", core.FORBIDDEN_MECHANISMS)
def test_guard_forbidden_mechanisms(k):
    with pytest.raises(cc.GateError):
        core.enforce_phase0a_config({**GOOD, k: True})


@pytest.mark.parametrize("layers", [[], [0], [40], [1.5], [True]])
def test_guard_invalid_layers(layers):
    with pytest.raises(cc.GateError):
        core.enforce_phase0a_config({**GOOD, "layers": layers})


def test_guard_missing_controls():
    with pytest.raises(cc.GateError):
        core.enforce_phase0a_config({**GOOD, "arms": ["T0", "L1"]})


@pytest.mark.parametrize("kw", [{"elapsed_s": 5400}, {"elapsed_s": -1}, {"elapsed_s": float("nan")},
                                {"elapsed_s": 1, "nonfinite": True}, {"elapsed_s": 1, "identity_mismatch": True},
                                {"elapsed_s": 1, "budget_g4h": 2.0}])
def test_kill_switch_triggers(kw):
    with pytest.raises(cc.GateError):
        core.check_kill_switch(**kw)


def test_kill_switch_ok():
    core.check_kill_switch(60)


# ---------------------------------------------------------------- vector math
def test_contrast_and_invalid():
    d = core.compute_contrast_vectors(np.ones((3, 4)), np.zeros((3, 4)))
    assert d.shape == (3, 4) and np.all(d == 1)
    with pytest.raises(cc.GateError):
        core.compute_contrast_vectors(np.ones((3, 4)), np.ones((2, 4)))
    with pytest.raises(cc.GateError):
        core.compute_contrast_vectors(np.full((1, 2), np.nan), np.ones((1, 2)))


def test_sigma_rms():
    assert core.compute_layer_sigma(np.full((5, 5), 3.0)) == pytest.approx(3.0)
    with pytest.raises(cc.GateError):
        core.compute_layer_sigma(np.zeros((2, 2)))


def test_normalize_to_sigma():
    v = core.normalize_to_sigma(np.array([3.0, 4.0]), 2.0, 1.5)
    assert np.linalg.norm(v) == pytest.approx(3.0, rel=1e-5)
    with pytest.raises(cc.GateError):
        core.normalize_to_sigma(np.ones(2), 1.0, 0.0)


@pytest.mark.parametrize("n", [2, 3, 10, 80])
def test_derangement(n):
    p = core.make_derangement_indices(n, 42)
    assert sorted(p) == list(range(n)) and all(j != i for i, j in enumerate(p))
    assert p == core.make_derangement_indices(n, 42)


def test_derangement_needs_two():
    with pytest.raises(cc.GateError):
        core.make_derangement_indices(1, 0)


def test_shuffled_norm_matched():
    d = np.random.default_rng(0).standard_normal((10, 8)).astype(np.float32)
    s, perm = core.make_shuffled_vectors(d, 42)
    assert np.allclose(np.linalg.norm(s, axis=1), np.linalg.norm(d, axis=1), rtol=1e-4)
    assert all(j != i for i, j in enumerate(perm))


def test_random_norm_matched():
    d = np.random.default_rng(1).standard_normal((10, 8)).astype(np.float32)
    r = core.make_norm_matched_random(d, 43)
    assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(d, axis=1), rtol=1e-4)
    assert not np.allclose(r, d)


def test_procrustes_rectangular_2048_to_2560():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 2048))
    y = rng.standard_normal((64, 2560))
    out = core.compute_procrustes_rotation(x, y)
    r = out["R"]
    assert r.shape == (2048, 2560)
    assert np.allclose(r @ r.T, np.eye(2048), atol=1e-8)   # orthonormal rows
    assert 0 <= out["residual_rel_l2"] <= 1.0001


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    x = rng.standard_normal((50, 16))
    out = core.compute_procrustes_rotation(x, x @ q)
    assert out["residual_rel_l2"] < 1e-8


def test_procrustes_invalid():
    with pytest.raises(cc.GateError):
        core.compute_procrustes_rotation(np.ones((3, 2)), np.ones((4, 2)))


# ---------------------------------------------------------------- stats & gates
def test_bootstrap_and_mcnemar():
    ci = core.paired_bootstrap_ci([1] * 20, [0] * 20, 200)
    assert ci["diff_mean"] == 1.0 and ci["ci_low"] > 0
    assert core.exact_mcnemar_pvalue([0] * 10, [1] * 10) < 0.01
    assert core.exact_mcnemar_pvalue([1, 0], [1, 0]) == 1.0
    with pytest.raises(cc.GateError):
        core.exact_mcnemar_pvalue([2], [1])


def _rec(dead, pas, tok, n=80):
    return [{"dead_end_rep": dead, "pass_at_1": pas, "total_tokens": tok} for _ in range(n)]


def _go():
    arms = {"T0": _rec(1, 0, 100), "T1": _rec(1, 1, 100), "L1": _rec(0, 1, 80), "L3": _rec(1, 1, 100),
            "L5": _rec(0, 1, 100)}
    return arms, {"T0": _rec(0, 1, 100, 30), "L1": _rec(0, 1, 100, 30)}


def test_gates_go():
    g = core.evaluate_phase0a_gates(*_go(), n_boot=200)
    assert g["verdict"] == "GO_PHASE_0B" and g["failing_reasons"] == []


def test_gates_fail_gate1_t0():
    arms, c = _go()
    arms["T0"] = _rec(0, 0, 100)
    g = core.evaluate_phase0a_gates(arms, c, n_boot=200)
    assert g["verdict"] == "DROP" and g["failing_reasons"] == ["gate1_instance_signal"]


def test_gates_fail_gate1_l3_shuffled():
    arms, c = _go()
    arms["L3"] = _rec(0, 1, 100)
    g = core.evaluate_phase0a_gates(arms, c, n_boot=200)
    assert g["verdict"] == "DROP" and "gate1_instance_signal" in g["failing_reasons"]


def test_gates_fail_gate2_t1():
    arms, c = _go()
    arms["L1"] = _rec(0, 1, 100)   # no token saving, L5 no pass gain
    g = core.evaluate_phase0a_gates(arms, c, n_boot=200)
    assert g["verdict"] == "DROP" and g["failing_reasons"] == ["gate2_beat_text"]


def test_gates_pass_gate2_via_l5_pass_ci():
    arms, c = _go()
    arms["L1"] = _rec(0, 1, 100)
    arms["T1"] = _rec(1, 0, 100)
    arms["L5"] = _rec(0, 1, 100)
    g = core.evaluate_phase0a_gates(arms, c, n_boot=200)
    assert g["gate2_beat_text"] and g["text_arms"]["L5"] and g["verdict"] == "GO_PHASE_0B"


def test_gates_fail_gate3_corruption():
    arms, c = _go()
    c["L1"] = _rec(0, 0, 100, 30)
    g = core.evaluate_phase0a_gates(arms, c, n_boot=200)
    assert g["verdict"] == "DROP" and g["failing_reasons"] == ["gate3_corruption"]


def test_gates_invalid_records_drop():
    g = core.evaluate_phase0a_gates({}, {})
    assert g["verdict"] == "DROP" and g["failing_reasons"][0].startswith("invalid records")


# ---------------------------------------------------------------- hooks
torch = pytest.importorskip("torch")


def _steer(out, vec, alpha=1.0):
    return core.build_qwen4_steer_hook(lambda: vec, lambda: alpha)(None, None, out)


def test_hook_alpha_zero_identity():
    x = torch.randn(2, 5, 8)
    assert _steer(x, torch.ones(2, 8), 0.0) is x
    t = (x, "extra")
    assert _steer(t, torch.ones(2, 8), 0) is t


def test_hook_3d_single_vector_last_pos_only():
    x = torch.zeros(3, 5, 4)
    y = _steer(x, torch.ones(4), 2.0)
    assert torch.all(y[:, -1] == 2) and torch.all(y[:, :-1] == 0) and torch.all(x == 0)


def test_hook_3d_batched_vectors():
    x = torch.zeros(3, 4, 2)
    v = torch.tensor([[1.0, 0], [0, 1.0], [2.0, 2.0]])
    y = _steer(x, v, 1.0)
    assert torch.equal(y[:, -1], v) and torch.all(y[:, :-1] == 0)


def test_hook_4d_hyper_connection():
    x = torch.zeros(2, 5, 4, 3)    # [B, S, n_streams, D]
    v = torch.tensor([[1.0, 2, 3], [4.0, 5, 6]])
    y = _steer(x, v, 1.0)
    assert torch.all(y[:, :-1] == 0)
    assert torch.equal(y[:, -1], v[:, None, :].expand(2, 4, 3))
    y1 = _steer(x, torch.ones(3), 1.0)
    assert torch.all(y1[:, -1] == 1) and torch.all(y1[:, :-1] == 0)


def test_hook_decode_step_and_tuple():
    x = torch.zeros(2, 1, 4)
    y = _steer((x, "kv"), torch.ones(4), 1.0)
    assert isinstance(y, tuple) and y[1] == "kv" and torch.all(y[0] == 1)


def test_hook_bad_shape():
    with pytest.raises(cc.GateError):
        _steer(torch.zeros(4, 4), torch.ones(4))


def test_capture_hook_3d_4d():
    store = []
    h = core.build_qwen4_capture_hook(store)
    h(None, None, torch.ones(2, 3, 4))
    h(None, None, (torch.ones(2, 3, 5, 4),))
    assert [tuple(s.shape) for s in store] == [(2, 4), (2, 4)]
    with pytest.raises(cc.GateError):
        h(None, None, torch.ones(4))


# ---------------------------------------------------------------- script / manifest
class Tok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
        if "enable_thinking" in kw and getattr(self, "strict", False):
            raise TypeError
        return "<u>" + msgs[0]["content"] + "<a>"


def test_format_prompt_and_fallback():
    assert scr.format_prompt(Tok(), "hi") == "<u>hi<a>"
    t = Tok()
    t.strict = True
    assert scr.format_prompt(t, "hi") == "<u>hi<a>"


def test_arm_prompts(items):
    it = dict(items[0], trace_a_used="TRACE")
    assert scr.arm_prompt("T0", it) == it["prompt"] == scr.arm_prompt("L3", it)
    assert scr.arm_prompt("T1", it) == scr.arm_prompt("L5", it)
    assert it["dead_end_bullet"] in scr.arm_prompt("T1", it)
    assert "TRACE" in scr.arm_prompt("F", it) and scr.arm_prompt("F", it) == scr.trace_prompt(it)
    with pytest.raises(cc.GateError):
        scr.arm_prompt("ZZ", it)


def test_split_items_promotes_reserve(items):
    cand = [t for t in items if t["split"] in ("cal", "eval", "reserve")]
    recs = [{"id": t["id"], "pass_at_1": 1} for t in cand]
    for r, t in zip(recs, cand):
        if t["split"] == "reserve":
            r["pass_at_1"] = 0
    cal, ev = scr.split_items(cand, recs)
    assert len(cal) == 40 and len(ev) == 80
    ids = [i["id"] for i in cal + ev]
    assert len(set(ids)) == 120
    assert sum(i["split"] == "reserve" for i in cal + ev) == 40
    assert not {i["id"] for i in cal} & {i["id"] for i in ev}


def test_split_items_all_pass_keeps_defaults(items):
    cand = [t for t in items if t["split"] in ("cal", "eval", "reserve")]
    cal, ev = scr.split_items(cand, [{"pass_at_1": 1} for _ in cand])
    assert {i["split"] for i in cal} == {"cal"} and {i["split"] for i in ev} == {"eval"}


def test_load_items_in_memory_when_no_default(monkeypatch, tmp_path):
    monkeypatch.setattr(scr, "DEFAULT_DATASET", tmp_path / "missing.json")
    assert len(scr.load_items()) == 190


def test_load_items_explicit_path(tmp_path):
    p = tmp_path / "d.json"
    p.write_text('[{"id": "x"}]')
    assert scr.load_items(str(p)) == [{"id": "x"}]


def test_dry_run_cli(tmp_path):
    assert scr.main(["--mode", "dry_run", "--out-dir", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "receipt.json").read_text())
    assert r["status"] == "PASS" and r["norms_match"] and (tmp_path / "SHA256SUMS").exists()


def test_cli_refuses_bad_budget_and_soft_prefix(tmp_path):
    with pytest.raises(cc.GateError):
        scr.main(["--budget-g4h", "2", "--out-dir", str(tmp_path)])
    with pytest.raises(cc.GateError):
        scr.main(["--soft-prefix", "--out-dir", str(tmp_path)])


def test_phase0a_requires_colab(tmp_path, monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    with pytest.raises(cc.GateError):
        scr.main(["--mode", "phase0a", "--out-dir", str(tmp_path)])


def test_manifest_valid():
    assert val.validate_manifest(MANIFEST) == []
    assert val.validate_script(PREP / "colab_latent_rotation_steer_screen.py") == []


@pytest.mark.parametrize("mut", [
    lambda m: m["budget_g4h"].__setitem__("ceiling_g4h", 2.0),
    lambda m: m.__setitem__("soft_prefix", True),
    lambda m: m.__setitem__("llama_batch_embd", True),
    lambda m: m.__setitem__("arms", m["arms"][:-1]),
    lambda m: m["gates"].__setitem__("instance_vs_t0", 0.05),
    lambda m: m["gates"].__setitem__("verdict", "always GO"),
])
def test_manifest_mutations_rejected(mut):
    m = json.loads(json.dumps(MANIFEST))
    mut(m)
    assert val.validate_latent_steer(m)


def test_notebook_valid():
    nb = json.loads((PREP / "colab_latent_rotation_steer_screen.ipynb").read_text())
    assert nb["nbformat"] == 4
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "%run colab_latent_rotation_steer_screen.py --mode phase0a --budget-g4h 1.5" in src


def test_validate_all_passes():
    assert val.validate_all() == []
    assert math.isfinite(core.MAX_BUDGET_G4H)
