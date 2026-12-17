import copy
import json
import math
import sys
from pathlib import Path

import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))
import colab_common as cc  # noqa: E402
import colab_dspruce_correction_head as ds  # noqa: E402
import validate_colab_package as val  # noqa: E402

M = json.loads((PREP / "manifests" / "colab_dspruce_correction_head.manifest.json").read_text())


def test_validator_passes_and_script_static():
    assert val.validate_manifest(M) == []
    assert val.validate_script(PREP / "colab_dspruce_correction_head.py") == []
    assert M["fixed_backbone_first"] is True and M["recurrent_shortlist_tail_mass"] is True
    ds.check_manifest_budget(M)


def test_budget_cap_negative_controls():
    for g in (5, 10, 15):
        ds.validate_budget(g)
    for g in (4.9, 15.1, 34):
        with pytest.raises(cc.GateError):
            ds.validate_budget(g)
    with pytest.raises(cc.GateError):
        ds.validate_budget(10, ["SpillKV"])
    with pytest.raises(cc.GateError):
        ds.validate_budget(10, ["ilogs"])
    bad = copy.deepcopy(M)
    bad["budget"]["ceiling_g4_h"] = 16
    with pytest.raises(cc.GateError):
        ds.check_manifest_budget(bad)
    with pytest.raises(cc.GateError):
        ds.preflight(ds.parse_args(["--g4h", "16"]))


def test_fixed_backbone_first_and_tail_math():
    ds.stage_plan("fixed_backbone", None)
    for lift in (None, 0.0):
        with pytest.raises(cc.GateError):
            ds.stage_plan("joint_fit", lift)
    ds.stage_plan("joint_fit", 0.03)
    base, table = [1.0, 2.0, 0.5], [[1, 0], [0, 1], [1, 1]]
    assert ds.corrected_shortlist(base, table, [0.0, 0.0]) == base  # zero-correction recovery
    st = ds.update_state([0.0, 0.0], [1.0, 2.0], 0.5)
    assert st == [0.5, 1.0]
    c = ds.corrected_shortlist(base, table, st)
    tail = [0.1, -1.0]
    t_lse = math.log(sum(math.exp(x) for x in tail))
    out = ds.tail_normalize(c, t_lse, max(tail))
    full = math.log(sum(math.exp(x) for x in c + tail))
    assert out["log_z"] == pytest.approx(full) and out["argmax_in_shortlist"]
    assert 0 < out["tail_mass"] < 1


def test_checkpoint_ledger_schema():
    assert set(ds.LEDGER_FIELDS) <= set(M["checkpoint"]["ledger"])
    assert set(cc.STATE_KEYS) <= set(M["checkpoint"]["state"]) and M["checkpoint"]["hard_cap_h"] == 24
    ok = {"step": 5, "epoch": 0, "best_val_kl": 0.1, "gpu_hours": 3.0, "stage": "fixed_backbone",
          "fixed_backbone_lift": None}
    assert ds.ledger_ok(ok)
    assert not ds.ledger_ok({**ok, "gpu_hours": 15.5})
    assert not ds.ledger_ok({k: v for k, v in ok.items() if k != "step"})


def test_go_drop_verdict():
    inc = {"mean_accept_len": 5.0, "accept_rate": 0.60, "tok_s": 100.0}
    good = {"export_load_parity": True, "row_parity": True, "zero_correction_recovery": True,
            "mean_accept_len": 5.4, "accept_rate": 0.62, "tok_s": 106.0}
    assert ds.go_drop(good, inc) == "GO"
    assert ds.go_drop({**good, "tok_s": 104.0}, inc) == "DROP"
    assert ds.go_drop(good, inc, aa_noise=0.08) == "DROP"
    assert ds.go_drop({**good, "row_parity": False}, inc) == "DROP"
    assert ds.go_drop({**good, "mean_accept_len": 5.0}, inc) == "DROP"
