import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "benchmark"))
import ds41f_pinned_expert_ab as m

NS = """Per-node process memory usage (in MBs) for PID 1 (x)
                           Node 0          Node 1          Node 2          Node 3           Total
Total                       10.00           10.00           60.00           20.00          100.00
"""

def test_abba():
    assert m.abba_order() == ["A", "B", "B", "A"]

def test_arm_b_unsets():
    assert m.ARMS["A"]["GGML_CUDA_NO_PINNED"] == "1" and m.ARMS["B"]["GGML_CUDA_NO_PINNED"] is None

def test_sdma():
    assert m.classify_sdma(4*1024*1024) == "sdma"
    assert m.classify_sdma(4*1024*1024 - 1) == "cu_blit"
    assert m.classify_sdma(6266880) == "sdma"

def test_numastat():
    ns = m.parse_numastat(NS)
    assert ns["per_node_MiB"][2] == 60.0 and ns["total_MiB"] == 100.0
    assert abs(m.locality(ns) - 0.8) < 1e-9

def test_parity():
    r = [{"workload": "tg128", "sha256": "x"}, {"workload": "tg128", "sha256": "x"},
         {"workload": "pp512", "sha256": "a"}, {"workload": "pp512", "sha256": "b"}]
    assert m.greedy_parity(r) == {"tg128": True, "pp512": False}

def test_receipt():
    ok = {"task": "t", "order": m.abba_order(), "runs": [], "parity": {}, "max_cpu_temp_c": 70, "wall_s": 1}
    assert m.validate_receipt(ok) == []
    assert m.validate_receipt(dict(ok, order=["A", "A", "B", "B"]))
    assert m.validate_receipt(dict(ok, max_cpu_temp_c=81))
    assert m.validate_receipt({})
