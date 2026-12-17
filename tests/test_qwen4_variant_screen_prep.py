import copy
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/analysis/qwen4_variant_screen_prep.py"
spec = importlib.util.spec_from_file_location("qwen4_variant_screen_prep", PATH)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


@pytest.mark.parametrize("name,builder", [("lean_v3", prep.build_lean_v3), ("hyperalignment", prep.build_hyperalignment), ("tablefree", prep.build_tablefree)])
def test_builders_validate(name, builder):
    receipt = prep.build_receipt()
    assert receipt["variants"][name] == builder()
    assert prep.validate_receipt(receipt) == []


@pytest.mark.parametrize("mutation,expected", [
    (lambda r: r["variants"]["lean_v3"].update(nvfp4_changed=True), "nvfp4_changed"),
    (lambda r: r["variants"]["lean_v3"].update(expert_quantization_changed=True), "expert_quantization_changed"),
    (lambda r: r["variants"]["tablefree"]["evaluation_slices"].remove("retrieval_grounded"), "evaluation_slices"),
    (lambda r: r["graphene_side_quest_carryover"].update(phone_fit_claimed=True), "phone_fit_claimed"),
    (lambda r: r.pop("graphene_side_quest_carryover"), "graphene_side_quest_carryover"),
    (lambda r: r.update(training_triggered=True), "training_triggered"),
    (lambda r: r["variants"]["hyperalignment"]["gates"].remove("safety_recheck"), "gates"),
    (lambda r: r["variants"]["lean_v3"]["gates"].remove("kld_parity"), "gates"),
])
def test_invalid_plans_fail(mutation, expected):
    receipt = copy.deepcopy(prep.build_receipt())
    mutation(receipt)
    assert any(expected in error for error in prep.validate_receipt(receipt))


def test_cli_round_trip_and_rejection(tmp_path):
    path = tmp_path / "receipt.json"
    assert prep.main(["--write-receipt", str(path)]) == 0
    assert prep.main(["--validate", str(path)]) == 0
    receipt = json.loads(path.read_text())
    receipt["training_triggered"] = True
    path.write_text(json.dumps(receipt))
    assert prep.main(["--validate", str(path)]) == 1
