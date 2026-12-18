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


def candidate_binding():
    return {'gguf_sha256': 'a' * 64, 'baseline_sha256': 'b' * 64, 'workload_sha256': 'c' * 64}


def baseline_binding():
    return {'gguf_sha256': 'b' * 64, 'workload_sha256': 'c' * 64}


def device_receipts():
    return {d: {**candidate_binding(), 'kld_mean': .001, 'aa_kld_band': .002, 'abba_cycles': 3, 'greedy_diffs': 0,
                'export_load_parity': True, 'row_parity': True, 'zero_correction_recovery': True}
            for d in ('MI210', 'ZEN5')}


def test_validator_passes_and_script_static():
    assert val.validate_manifest(M) == []
    assert val.validate_script(PREP / "colab_dspruce_correction_head.py") == []
    assert M["fixed_backbone_first"] is True and M["recurrent_shortlist_tail_mass"] is True
    ds.check_manifest_budget(M)


def test_budget_cap_negative_controls():
    for g in (0.01, 1.5, 5, 10, 15):
        ds.validate_budget(g)
    for g in (0, -1, float("nan"), float("inf"), 15.1, 34):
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
    inc = {"mean_accept_len": 5.0, "accept_rate": 0.60, "tok_s": 100.0, **baseline_binding()}
    good = {"export_load_parity": True, "row_parity": True, "zero_correction_recovery": True,
            "mean_accept_len": 5.4, "accept_rate": 0.62, "tok_s": 106.0,
            "kld_mean": .001, "aa_kld_band": .002, "abba_cycles": 3,
            "devices": ["MI210", "ZEN5"], "greedy_diffs": 0, "device_receipts": device_receipts(), **candidate_binding()}
    assert ds.go_drop(good, inc, aa_noise=.02) == "GO"
    assert ds.go_drop({**good, "tok_s": 104.0}, inc, aa_noise=.02) == "DROP"
    assert ds.go_drop(good, inc, aa_noise=0.08) == "DROP"
    assert ds.go_drop({**good, "row_parity": False}, inc, aa_noise=.02) == "DROP"
    assert ds.go_drop({**good, "mean_accept_len": 5.0}, inc, aa_noise=.02) == "DROP"


@pytest.mark.parametrize('key', ['export_load_parity', 'row_parity', 'zero_correction_recovery',
                                 'mean_accept_len', 'accept_rate', 'tok_s', 'kld_mean',
                                 'aa_kld_band', 'abba_cycles', 'devices', 'greedy_diffs', 'device_receipts', 'gguf_sha256',
                                 'baseline_sha256', 'workload_sha256'])
def test_missing_evidence_is_no_go(key):
    good = {'export_load_parity': True, 'row_parity': True, 'zero_correction_recovery': True,
            'mean_accept_len': 6., 'accept_rate': .7, 'tok_s': 110., 'kld_mean': .001,
            'aa_kld_band': .002, 'abba_cycles': 3, 'devices': ['MI210', 'ZEN5'], 'greedy_diffs': 0, 'device_receipts': device_receipts(), **candidate_binding()}
    inc = {'mean_accept_len': 5., 'accept_rate': .6, 'tok_s': 100., **baseline_binding()}
    assert ds.go_drop({k: v for k, v in good.items() if k != key}, inc, .01) == 'NO_GO'
    assert ds.go_drop(good, inc) == 'NO_GO'


@pytest.mark.parametrize('patch, expected', [
    ({'kld_mean': .006}, 'DROP'), ({'aa_kld_band': .0005}, 'DROP'),
    ({'abba_cycles': 2}, 'DROP'), ({'devices': ['MI210']}, 'NO_GO'),
    ({'kld_mean': float('nan')}, 'NO_GO'), ({'greedy_diffs': 1}, 'DROP'),
    ({'tok_s': float('inf')}, 'NO_GO'), ({'accept_rate': 1.1}, 'NO_GO'),
    ({'row_parity': 'true'}, 'NO_GO')])
def test_strict_gate(patch, expected):
    good = {'export_load_parity': True, 'row_parity': True, 'zero_correction_recovery': True,
            'mean_accept_len': 6., 'accept_rate': .7, 'tok_s': 110., 'kld_mean': .001,
            'aa_kld_band': .002, 'abba_cycles': 3, 'devices': ['MI210', 'ZEN5'], 'greedy_diffs': 0, 'device_receipts': device_receipts(), **candidate_binding()}
    inc = {'mean_accept_len': 5., 'accept_rate': .6, 'tok_s': 100., **baseline_binding()}
    assert ds.go_drop({**good, **patch}, inc, .02) == expected
    assert ds.go_drop(good, inc, .11) == 'DROP'


def test_default_factory_and_small_smoke():
    args = ds.parse_args(['--resume-smoke', '--g4h', '1.5'])
    assert args.trainer == ds.DEFAULT_TRAINER
    assert args.resume_smoke and args.g4h == 1.5
    assert ds.preflight(args)['formulation'] == {
        'shortlist_M': 128, 'state_r': 256, 'teacher_bins': 513, 'zero_correction_recovery': True}


@pytest.mark.parametrize('device', ['MI210', 'ZEN5'])
def test_each_device_requires_its_own_kld_aa_abba_parity(device):
    r = {'export_load_parity': True, 'row_parity': True, 'zero_correction_recovery': True,
         'mean_accept_len': 6., 'accept_rate': .7, 'tok_s': 110., 'kld_mean': .001,
         'aa_kld_band': .002, 'abba_cycles': 3, 'devices': ['MI210', 'ZEN5'], 'greedy_diffs': 0,
         'device_receipts': device_receipts(), **candidate_binding()}
    inc = {'mean_accept_len': 5., 'accept_rate': .6, 'tok_s': 100., **baseline_binding()}
    del r['device_receipts'][device]['aa_kld_band']
    assert ds.go_drop(r, inc, .01) == 'NO_GO'
    r['device_receipts'] = device_receipts()
    r['device_receipts'][device]['kld_mean'] = .003  # Below .005 but outside this device's A/A band.
    assert ds.go_drop(r, inc, .01) == 'DROP'


def test_gate_rejects_receipts_from_another_candidate_or_workload():
    r = {'export_load_parity': True, 'row_parity': True, 'zero_correction_recovery': True,
         'mean_accept_len': 6., 'accept_rate': .7, 'tok_s': 110., 'kld_mean': .001,
         'aa_kld_band': .002, 'abba_cycles': 3, 'devices': ['MI210', 'ZEN5'], 'greedy_diffs': 0,
         'device_receipts': device_receipts(), **candidate_binding()}
    inc = {'mean_accept_len': 5., 'accept_rate': .6, 'tok_s': 100., **baseline_binding()}
    assert ds.go_drop(r, inc, .01) == 'GO'
    assert ds.go_drop({**r, 'gguf_sha256': 'f' * 64}, inc, .01) == 'NO_GO'
    assert ds.go_drop(r, {**inc, 'workload_sha256': 'f' * 64}, .01) == 'NO_GO'
    assert ds.go_drop({**r, 'baseline_sha256': 'unknown'}, inc, .01) == 'NO_GO'
