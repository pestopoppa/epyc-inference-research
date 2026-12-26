import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "inf88_audit", ROOT / "scripts/analysis/inf88_znver5_amdclang_audit.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
DATA = ROOT / "data/2026-12-26/inf88_znver5_amdclang_audit_20261226.json"


def test_gather_and_zmm_parse():
    m = mod.parse_x86_metrics("\tvpgatherdd\t(%rax,%zmm1,4), %zmm2{%k1}\n\tvmovss\t(%rax), %xmm0\n")
    assert m["gather_instrs"] == 1 and m["zmm_instrs"] == 1 and m["scalar_load_instrs"] == 1


def test_reduction_parse():
    m = mod.parse_x86_metrics("\tvfmadd231ps\t%zmm1, %zmm2, %zmm0\n\tvaddss\t%xmm1, %xmm0, %xmm0\n")
    assert m["packed_fp_add_fma"] == 1 and m["scalar_fp_add_fma"] == 1


def test_masked_store_parse():
    m = mod.parse_x86_metrics("\tvmovups\t%zmm0, (%rdi){%k1}\n\tvmovdqu\t%ymm0, (%rsi)\n\tvmovss\t%xmm0, (%rdx)\n")
    assert m["kmask_store_instrs"] == 1 and m["vector_store_instrs"] == 2 and m["scalar_store_instrs"] == 1


def test_gfx_parse():
    asm = "  .vgpr_count: 66\n  .agpr_count: 4\n  .sgpr_count: 29\n  .vgpr_spill_count: 3\n" \
          "  scratch_store_dword v1, off, s0\n  scratch_load_dword v2, off, s0\n"
    m = mod.parse_gfx_metrics(asm)
    assert (m["vgpr_count"], m["agpr_count"], m["sgpr_count"], m["vgpr_spill_count"]) == (66, 4, 29, 3)
    assert m["scratch_instrs"] == 2


def test_reproducer_packaging():
    clean = mod.classify({}, {}, False)
    assert clean["classification"] == "CLEAN_CLOSE" and mod.package_reproducer(clean, {}, {}) is None
    hip = {"default": {"metrics": {"vgpr_count": 50, "scratch_instrs": 0}},
           "v": {"metrics": {"vgpr_count": 64, "scratch_instrs": 4}}}
    cls = mod.classify({}, hip, False)
    assert cls["classification"] == "CONFIRMED_CANDIDATE"
    rep = mod.package_reproducer(cls, {"k": "int x;"}, {"gcc": "15"})
    assert rep["ticket"] == "INF-88" and len(rep["sources"]["k"]["sha256"]) == 64


def test_generated_json_schema():
    d = json.loads(DATA.read_text())
    assert d["execution"]["gpu_execution"] is False
    for k in ("toolchains", "absent_toolchains", "cpu_kernels", "hip_kernels", "classification", "source_sha256"):
        assert k in d
    assert set(d["cpu_kernels"]) == {"gather", "reduction", "masked_store"}
    assert set(d["hip_kernels"]) == {"default", "launch_bounds_256_2", "early_inline_all"}
    for v in d["hip_kernels"].values():
        assert v["metrics"]["vgpr_count"] is not None
    assert d["classification"]["classification"] in {"CLEAN_CLOSE", "CONFIRMED_CANDIDATE"}
