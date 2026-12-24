"""CPU checks for the Colab capture runner."""

import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import run_act_probe_colab as runner


def test_wall_clock_and_invalid_limits():
    now = [10.0]
    clock = runner.WallClock(0.5, clock=lambda: now[0])
    now[0] += 1799
    assert clock.elapsed() == 1799
    assert clock.remaining() == 1
    clock.check("before deadline")
    now[0] += 1
    with pytest.raises(runner.ProbeError, match="capture"):
        clock.check("capture")
    for limit in (0, -1, math.nan, math.inf):
        with pytest.raises(runner.ProbeError):
            runner.WallClock(limit)


def test_checkpoint_resume_and_failed_phase(tmp_path):
    ctx = {"out": tmp_path, "clock": runner.WallClock(1)}
    calls = []

    def phase(_):
        calls.append(True)
        return {"rows": 3}

    (tmp_path / "capture.json").write_text("{")
    first, skipped = runner.run_phase(ctx, "capture", phase)
    assert not skipped
    assert first["rows"] == 3
    assert first["seconds"] >= 0
    assert runner.run_phase(ctx, "capture", phase) == (first, True)
    assert calls == [True]

    def failed(_):
        raise runner.ProbeError("failed capture")

    with pytest.raises(runner.ProbeError, match="failed capture"):
        runner.run_phase(ctx, "failed", failed)
    assert not (tmp_path / "failed.json").exists()


def test_atomic_artifacts_reject_nonfinite(tmp_path):
    path = tmp_path / "x.npz"
    runner.write_npz(path, X=np.array([1.0]))
    with pytest.raises(runner.ProbeError, match="nonfinite X"):
        runner.write_npz(path, X=np.array([np.inf]))
    with np.load(path) as data:
        np.testing.assert_array_equal(data["X"], [1.0])
    with pytest.raises(ValueError):
        runner.write_json(tmp_path / "x.json", {"bad": math.nan})
    assert list(tmp_path.iterdir()) == [path]


def test_prompt_template_fallback_and_jsonl(tmp_path):
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append(kwargs)
            assert messages == [{"role": "user", "content": "question"}]
            if "enable_thinking" in kwargs:
                raise TypeError("unsupported")
            return "rendered"

    path = tmp_path / "rows.jsonl"
    path.write_text('\n{"prompt":"question"}\n')
    assert runner.render_prompt(Tokenizer(), runner.read_jsonl(path)[0]["prompt"]) == "rendered"
    assert calls == [
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
        {"tokenize": False, "add_generation_prompt": True},
    ]
    path.write_text("[]\n")
    with pytest.raises(runner.ProbeError):
        runner.read_jsonl(path)


def test_predictive_entropy():
    import torch

    p = torch.tensor([0.75, 0.25], dtype=torch.float64)
    logits = p.log().repeat(65, 1)
    logits[0, 0] = torch.nan
    logits[-1] = 0
    expected = (63 * -(p * p.log()).sum().item() + math.log(2)) / 64
    assert runner.predictive_entropy(logits) == pytest.approx(expected, abs=1e-6)
    assert runner.predictive_entropy(torch.zeros(3, 10)) == pytest.approx(math.log(10))
    assert runner.predictive_entropy(torch.tensor([[1000.0, -1000.0]])) == pytest.approx(0)
    logits[-1, 0] = torch.inf
    with pytest.raises(runner.ProbeError, match="nonfinite"):
        runner.predictive_entropy(logits)
    with pytest.raises(runner.ProbeError, match="nonempty"):
        runner.predictive_entropy(torch.empty(0, 2))


@pytest.fixture
def captures():
    rng = np.random.default_rng(42)
    n, t, turns = 40, 20, 4
    y = np.arange(n) % 2
    x = rng.normal(size=(n, 4, 3)).astype(np.float32)
    x[:, :, 0] += 2 * y[:, None]
    xd = rng.normal(size=(t * turns, 4, 3)).astype(np.float32)
    return (
        {"X_layers": x, "y": y, "kl": rng.normal(size=n), "eg2": rng.normal(size=n)},
        {"X_layers": xd, "traj": np.repeat(np.arange(t, dtype=np.int32), turns),
             "turn": np.tile(np.arange(1, turns + 1, dtype=np.int32), t),
             "entropy": rng.uniform(size=t * turns).astype(np.float32),
             "verifier_outcome": np.where(np.arange(t) % 2, "failure", "success"),
             "success_predicate": np.full(t, "verified")},
        {"Xt_layers": np.concatenate([x, x[:, :, :1]], axis=2)},
    )


@pytest.mark.parametrize("index", [None, 0, 1, 2, 3])
def test_capture_assembly(tmp_path, captures, index):
    pregen, deadend, second = captures
    runner.assemble_captures(tmp_path, *captures, index=index)
    src, dst = pregen["X_layers"], second["Xt_layers"]
    transfer = 2 if index is None else index
    with np.load(tmp_path / "pregen.npz") as data:
        assert set(data.files) == {"X", "y", "kl", "eg2"}
        np.testing.assert_array_equal(data["X"], src.reshape(len(src), 12) if index is None else src[:, index])
    with np.load(tmp_path / "deadend.npz", allow_pickle=False) as data:
        assert set(data.files) == {"X", "traj", "turn", "entropy", "verifier_outcome", "success_predicate"}
        xd = deadend["X_layers"]
        np.testing.assert_array_equal(data["X"], xd.reshape(len(xd), 12) if index is None else xd[:, index])
        for key in ("traj", "turn", "entropy", "verifier_outcome", "success_predicate"):
            np.testing.assert_array_equal(data[key], deadend[key])
    with np.load(tmp_path / "translatent.npz") as data:
        assert set(data.files) == {"Xs", "Xt", "y", "eg2"}
        np.testing.assert_array_equal(data["Xs"], src[:, transfer])
        np.testing.assert_array_equal(data["Xt"], dst[:, transfer])
        np.testing.assert_array_equal(data["y"], pregen["y"])
        np.testing.assert_array_equal(data["eg2"], pregen["eg2"])


def test_layer_selection_rejects_bad_shapes(captures):
    with pytest.raises(runner.ProbeError, match="tap tensor shape"):
        runner.select_layers(np.zeros((3, 2, 8)), None)
    with pytest.raises(runner.ProbeError, match="tap index"):
        runner.select_layers(captures[0]["X_layers"], -1)


@pytest.fixture
def eir_dir(tmp_path):
    root = Path(os.environ.get("EIR_DIR", "/mnt/raid0/llm/epyc-inference-research"))
    relative = Path("scripts/analysis/act_probe_deadend_screen.py")
    if (root / relative).is_file():
        return root
    # The stage checkout may only have the screen on origin/main.
    source = subprocess.check_output(
        ["nice", "-n", "19", "taskset", "-c", "20-23", "git", "-C", str(root),
         "show", f"origin/main:{relative}"],
    )
    checkout = tmp_path / "eir"
    screen = checkout / relative
    screen.parent.mkdir(parents=True)
    screen.write_bytes(source)
    return checkout


def test_real_phase4_and_main_resume(tmp_path, captures, eir_dir):
    out = tmp_path / "out"
    for phase, data in zip((runner.PREGEN, runner.DEADEND, runner.SECOND), captures):
        runner.write_npz(out / f"{phase}.npz", **data)
        runner.write_json(out / f"{phase}.json", {"status": "done", "seconds": 1})
    ctx = {"out": out, "args": SimpleNamespace(eir_dir=eir_dir), "clock": runner.WallClock(1)}
    record, skipped = runner.run_phase(ctx, runner.SCREEN, runner.phase4_screen)
    assert not skipped
    assert record["status"] == "done"
    receipt = json.loads((out / "screen_receipt.json").read_text())
    assert receipt["primary_transfer_layer"] == 28
    assert set(receipt["per_layer"]) == {"10", "19", "28", "37"}
    screen = runner._import_screen(eir_dir)
    for result in [receipt, *receipt["per_layer"].values()]:
        expected, missing = screen.run_captures(Path(result["captures_dir"]))
        assert not missing
        assert result["results"] == expected
        assert result["verdict"] in {"GO", "DROP"}
        a, b, c = [result["results"][gate] for gate in "abc"]
        assert {"probe_auroc", "shuffled_lift_p95", "matched_norm_lift"} <= a["eg2"].keys()
        assert {"row_auroc_probe", "shuffled_lift_p95", "matched_norm_lift"} <= b.keys()
        assert {"rotated_probe_auroc", "shuffled_lift_p95", "random_rotation_lift"} <= c.keys()
    assert runner.main(["--out", str(out), "--eir-dir", str(eir_dir)]) == 0
    pilot = json.loads((out / "pilot_receipt.json").read_text())
    assert pilot["results"] == receipt["results"]
    assert pilot["per_layer"] == receipt["per_layer"]
    assert all(phase["resumed"] for phase in pilot["phases"].values())
    assert pilot["wall_seconds"] >= 0
