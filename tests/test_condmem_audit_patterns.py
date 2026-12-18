import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cm", ROOT / "scripts/analysis/condmem_audit_patterns.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)
DATA = ROOT / "data/s2-dec18-intake-20261218"


def test_residency_rejects_simulated():
    r = cm.audit_residency_and_bytes({"uses_nn_embedding": True, "model_to_device": True,
                                      "fsdp_strategy": "FULL_SHARD", "claimed_bytes_per_tok": 640})
    assert not r["passed"] and len(r["failures"]) >= 4


def test_residency_passes_real():
    r = cm.audit_residency_and_bytes({"real_cpu_offload": True, "claimed_bytes_per_tok": 640,
                                      "measured": {"minflt": 1, "majflt": 0, "n_bytes_src": 640}})
    assert r["passed"]
    assert cm.chorus_bytes_per_token() == 640
    assert abs(cm.ple_bank_params_millions() - 1258.291) < 0.01 or cm.ple_bank_params_millions() > 1000


def test_residency_wrong_bytes():
    r = cm.audit_residency_and_bytes({"real_cpu_offload": True, "claimed_bytes_per_tok": 1,
                                      "measured": {"minflt": 0, "majflt": 0, "n_bytes_src": 1}})
    assert not r["passed"]


def test_sigsoftmax_order_vs_probability():
    s = cm.sigsoftmax_shift_stats(1.0, 0.0)
    assert s["argmax_preserved"] and s["rank_preserved"]
    assert s["kl_p_q"] > 0 and s["max_prob_diff"] > 0


def test_distribution_gate():
    ok = {"alpha": 1.0, "keeps_nonlinear_z_plus_logsigmoid": True}
    assert cm.audit_distribution_parity(ok)["passed"]
    assert not cm.audit_distribution_parity({**ok, "keeps_nonlinear_z_plus_logsigmoid": False})["passed"]
    assert not cm.audit_distribution_parity({**ok, "alpha": 0})["passed"]
    assert not cm.audit_distribution_parity({**ok, "folds_tied_lowrank_input": True})["passed"]
    full = {**ok, "folds_tied_lowrank_input": True, "separate_effective_in_out_tables": True,
            "quant_parity_checked": True, "nonlinear_output_metadata": True}
    assert cm.audit_distribution_parity(full)["passed"]


def test_serving_cost():
    assert abs(cm.sigsoftmax_buffer_gib() - 0.489) < 0.002
    bad = cm.audit_serving_cost_accounting({"claims_zero_lm_head_overhead": True,
                                            "export_format": "pt", "documented_format": "safetensors"})
    assert not bad["passed"] and len(bad["failures"]) == 5
    good = cm.audit_serving_cost_accounting({"accounts_param_growth": True, "accounts_linear_flops": True,
                                             "accounts_peak_buffer": True, "compute_matched_depth": True,
                                             "export_format": "st", "documented_format": "st"})
    assert good["passed"]


def test_aggregate_means():
    moe = {"claims_win": True,
           "baseline": {**{f"t{i}": 50.0 for i in range(7)}, "boolq": 60.24},
           "candidate": {**{f"t{i}": 50.9 for i in range(7)}, "boolq": 52.63}}
    r = cm.audit_aggregate_task_means(moe)
    assert r["wins"] == 7 and r["n_tasks"] == 8 and not r["passed"]
    full = {"claims_win": True, "baseline": {"a": 1.0, "b": 2.0}, "candidate": {"a": 2.0, "b": 2.5}}
    assert cm.audit_aggregate_task_means(full)["passed"]


def test_license_eval_reference():
    assert not cm.audit_license_and_eval_reference({"has_license": False})["passed"]
    assert not cm.audit_license_and_eval_reference(
        {"has_license": True, "depends_on_eval_reference": True})["passed"]
    assert cm.audit_license_and_eval_reference({"has_license": True})["passed"]


def test_engram_receipts(tmp_path):
    if cm.ENGRAM_CPP.exists():
        r = cm.inspect_dsv41_engram_receipts()
        assert r["passed"] and not r["chorus_voltron_loader"]
    p = tmp_path / "x.cpp"
    p.write_text("// chorus loader")
    assert not cm.inspect_dsv41_engram_receipts(p)["passed"]
    assert not cm.inspect_dsv41_engram_receipts(tmp_path / "none.cpp")["passed"]


def test_generated_outputs(tmp_path):
    j, m = tmp_path / "a.json", tmp_path / "a.md"
    assert cm.main(["--output-json", str(j), "--output-md", str(m)]) == 0
    rep = json.loads(j.read_text())
    assert len(rep["gates"]) == 6 and all("passed" in g for g in rep["gates"])
    assert "Checklist" in m.read_text()


def test_committed_artifacts_no_long_digits():
    for p in (DATA / "DS41F-CONDMEM-AUDIT-PATTERNS-1.json", DATA / "DS41F-CONDMEM-AUDIT-CHECKLIST.md",
              ROOT / "scripts/analysis/condmem_audit_patterns.py", Path(__file__)):
        assert p.exists()
        assert not re.search(r"\d{12,19}", p.read_text()), p
    rep = json.loads((DATA / "DS41F-CONDMEM-AUDIT-PATTERNS-1.json").read_text())
    assert rep["id"] == "DS41F-CONDMEM-AUDIT-PATTERNS-1"
