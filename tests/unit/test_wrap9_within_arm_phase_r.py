import json
import subprocess
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "analysis"))
import wrap9_within_arm_phase_r as m

ARCH = Path("/mnt/raid0/llm/views/epyc-root-main/docs/design/inf70-r2362-evidence-20261102/raw-evidence.tar.gz")
RES = Path(__file__).parents[2] / "data/wrap9-phase-r-within-arm-20261224/RESULT.json"


def _mk(tmp, name, evict, tps_ms):
    (tmp / f"{name}.timeline").write_text(f"14:00:00 +0s ARM {name}\n14:01:00 +{evict}s try 1 evict done | x\n")
    (tmp / f"{name}.rows.jsonl").write_text(json.dumps({"pred_n": 100, "pred_ms": tps_ms}) + "\n"
        + json.dumps({"pred_n": 5, "pred_ms": 1}) + "\n")  # below floor, excluded


def test_synthetic_within_arm(tmp_path):
    for a, ev, ms in (("R_C1", (100, 120, 140), (5000, 5200, 5400)), ("R_C3", (0, 50, 100), (4000, 4100, 4200))):
        for i in (1, 2, 3):
            _mk(tmp_path, f"{a}_r{i}", ev[i - 1], ms[i - 1])
    r = m.analyse(tmp_path)
    assert r["arms"]["R_C1"]["mean_evict_s"] == 120
    assert r["arms"]["R_C1"]["within_arm_slope_tps_per_evict_s"] < 0
    assert len(r["matched_pairs"]) == 3
    assert r["naive_arm_mean_ratio_R_C3_over_R_C1"] > 1


def test_committed_receipt_matches_archive_figures():
    r = json.loads(RES.read_text())
    assert r["arms"]["R_C1"]["mean_evict_s"] == 125.0
    assert round(r["arms"]["R_C3"]["mean_evict_s"]) == 74
    assert r["simpson_sign_inversion"] is False  # honestly NOT reproduced on this data


@pytest.mark.skipif(not ARCH.exists(), reason="archive absent")
def test_replay_from_archive(tmp_path):
    subprocess.run(["tar", "xzf", str(ARCH), "-C", str(tmp_path)], check=True)
    assert m.analyse(tmp_path / "runs") == json.loads(RES.read_text())
