import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import ds41f_gsq_rco_iq1m_place as m

ARM1 = Path("/mnt/raid0/llm/tmp/s1_ds41f_iq1m_run/result_arm1_native.json")


def _rows(tg1, tg4=40.0):
    mk = lambda pp, pl, tg: {"pp": pp, "tg": 128, "pl": pl, "speed_pp": 100.0, "speed_tg": tg}
    return {"runs": [{"rows": [mk(512, 1, tg1), mk(512, 4, tg4)]}]}


def _arm(tg1=20.0, kld=None, passed=16, temp=50.0, c26=17.0, kld_key="kld_vs_arm1"):
    d = {"batched_bench_2gpu": _rows(tg1),
         "batched_bench_2gpu_d4k": {"runs": [{"rows": [{"pp": 4096, "tg": 128, "pl": 1, "speed_pp": 120.0, "speed_tg": tg1}]}]},
         "batched_bench_1gpu_c26_ctrl": _rows(c26),
         "t4_holdout": {"summary": {"total_passed_int": passed, "total_items": 16, "by_group": {}}, "np4_http": {"sum_slot_tps": 30},
                        "thermal_loaded": {"max_temp_c": temp, "gpu_max_temp_c": 40.0}}}
    if kld is not None:
        d[kld_key] = {"metrics": {"ppl_q": 4.0, "mean_kld": kld, "max_kld": 0.1, "same_top_p_pct": 99.0,
                                  "ear_full_vocab_pct": 99.0, "ear_pinsker_floor_pct": 98.0}}
    return d


def good():
    a1 = _arm(tg1=17.0, c26=17.0)
    a1["kld_aa_floor"] = {"metrics": {"ppl_q": 3.7, "mean_kld": 0.0}}
    return a1, _arm(tg1=25.0, kld=0.004), _arm(tg1=26.0, kld=0.006)


def test_commands():
    for a in m.ARMS:
        c = m.build_command(a)
        assert c[:5] == ["numactl", "--interleave=2,3", "taskset", "-c", "48-95"][:5]
        assert c[c.index("-t") + 1] == "48"
    assert "--ple" not in m.build_command("arm1_native")
    assert m.build_command("arm2_iq1m_q5k_engram")[m.build_command("arm2_iq1m_q5k_engram").index("--ple") + 1] == m.NATIVE_ENGRAM_SHARD
    assert m.build_command("arm3_iq1m_iq4nl_engram").count(m.IQ4NL_ENGRAM_SHARD) == 1
    with pytest.raises(ValueError):
        m.build_command("nope")


def test_96t_rejected():
    with pytest.raises(ValueError):
        m.build_command("arm1_native", threads=96)
    with pytest.raises(ValueError):
        m.build_command("arm1_native", threads=49)


def test_thermal_abort():
    m.build_command("arm1_native", thermal_c=79.9)
    with pytest.raises(ValueError):
        m.build_command("arm1_native", thermal_c=80.0)


def test_sha(tmp_path):
    man = {}
    for f in m.SHA_FILES:
        (tmp_path / f).write_bytes(f.encode())
        man[f] = hashlib.sha256(f.encode()).hexdigest()
    assert m.verify_sha(man, str(tmp_path))["ok"]
    man[m.SHA_FILES[0]] = "0" * 64
    r = m.verify_sha(man, str(tmp_path))
    assert not r["ok"] and r["mismatch"] == [m.SHA_FILES[0]]
    del man[m.SHA_FILES[1]]
    assert m.SHA_FILES[1] in m.verify_sha(man)["missing"]
    txt = "\n".join(f"{'a'*64}  /x/{f}" for f in m.SHA_FILES)
    assert set(m.parse_sha_manifest(txt)) == set(m.SHA_FILES)


def test_decomposition_and_speedups():
    r = m.compile_receipt(*good())
    d = r["kld_decomposition"]
    assert d["end_to_end_arm3_vs_arm1"]["mean_kld"] == 0.006
    assert d["engram_delta_arm3_vs_arm2"]["mean_kld"] == pytest.approx(0.002)
    assert d["engram_delta_derived_by_subtraction"]
    assert r["speedups"]["arm2_over_arm1"]["np1_tg128"] == pytest.approx(25 / 17)
    assert r["speedups"]["arm3_over_arm1"]["np1_tg128"] == pytest.approx(26 / 17)
    assert r["speedups"]["arm3_over_c26_1gpu"]["np1_tg128"] == pytest.approx(26 / 17)
    assert r["verdict"] == "PROMOTE_CANDIDATE" and r["failing_gates"] == []


def test_direct_engram_delta_used():
    a1, a2, a3 = good()
    a3["kld_vs_arm2"] = {"metrics": {"mean_kld": 0.0049}}
    assert m.compile_receipt(a1, a2, a3)["verdict"] == "PROMOTE_CANDIDATE"
    a3["kld_vs_arm2"] = {"metrics": {"mean_kld": 0.0051}}
    r = m.compile_receipt(a1, a2, a3)
    assert r["verdict"] == "NO_KEEP" and any("engram" in g for g in r["failing_gates"])


@pytest.mark.parametrize("mut,frag", [
    (lambda a: a[2].update(kld_vs_arm1={"metrics": {"mean_kld": 0.02}}), "end_to_end"),
    (lambda a: a[2]["t4_holdout"]["summary"].update(total_passed_int=14), "t4_drop"),
    (lambda a: a[2]["t4_holdout"]["thermal_loaded"].update(max_temp_c=80.0), "thermal"),
    (lambda a: a[2].update(batched_bench_2gpu=_rows(10.0)), "speed_gate"),
    (lambda a: a[2].pop("kld_vs_arm1"), "end_to_end"),
])
def test_no_keep(mut, frag):
    a = list(map(copy.deepcopy, good()))
    mut(a)
    r = m.compile_receipt(*a)
    assert r["verdict"] == "NO_KEEP" and any(frag in g for g in r["failing_gates"])


def test_sha_failure_blocks():
    r = m.compile_receipt(*good(), sha_manifest={})
    assert r["verdict"] == "NO_KEEP" and "sha256_manifest_failed" in r["failing_gates"]


def test_cli(tmp_path):
    p = []
    for i, a in enumerate(good()):
        f = tmp_path / f"a{i}.json"
        f.write_text(json.dumps(a))
        p.append(str(f))
    out = tmp_path / "o.json"
    assert m.main(["--arm1", p[0], "--arm2", p[1], "--arm3", p[2], "--out-json", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "PROMOTE_CANDIDATE"


@pytest.mark.skipif(not ARM1.exists(), reason="live arm1 json absent")
def test_live_arm1_schema():
    d = json.loads(ARM1.read_text())
    s = m.extract_speeds(d)
    assert all(v and v > 0 for v in s.values())
    aa = m.kld_metrics(d, "kld_aa_floor")
    assert aa["same_top_p_pct"] == 100.0 and aa["ear_pinsker_floor_pct"] == 100.0
    assert m.max_thermal(d) < 80.0
    assert d["t4_holdout"]["summary"]["total_passed_int"] == 16
