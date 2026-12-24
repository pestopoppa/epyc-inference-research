import json
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "data/ernie-rocm-next-20261224/ERNIE_ROCM_NEXT_PLAN.json"
plan = json.loads(P.read_text())


def test_schema_keys():
    for k in ("schema_version", "hold", "pinned_source", "hypotheses", "arms", "detector", "decision"):
        assert k in plan
    assert len(plan["pinned_source"]["ernie_variants_sha"]) == 40


def test_non_dit_coverage():
    comps = {h["component"] for h in plan["hypotheses"]}
    assert {"vae", "attention"} <= comps
    flags = {f for a in plan["arms"] for f in a["flags"]}
    assert {"--vae-on-cpu", "--diffusion-fa", "--vae-tiling"} <= flags
    assert all(a["id"] for a in plan["arms"]) and plan["arms"][0]["role"] == "baseline"


def test_detector_quantitative():
    d = plan["detector"]
    assert d["white_frame"]["pixel_std_max"] < d["non_blank"]["pixel_std_min"]
    assert d["white_frame"]["pixel_mean_min"] >= 250
    assert d["nan_check"]["latent_nonfinite_count_max"] == 0


def test_gpu_hold_preserved():
    h = plan["hold"]
    assert h["gpu_hold_active"] is True
    assert h["gpu_execution_performed"] is False
    assert plan["mode"] == "zero-inference-prep"
