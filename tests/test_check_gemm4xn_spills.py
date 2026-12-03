import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/check_gemm4xn_spills.py"
spec = importlib.util.spec_from_file_location("spill_checker", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

SNIPPET = """\
0000000000000100 <gemm4x_clean>:
 100: sub $0x80,%rsp
 104: vmovdqu64 %zmm1,0x40(%rsp)
 108: vfmadd231ps %zmm1,%zmm2,%zmm3
 10c: jne 108 <gemm4x_clean+0x8>
0000000000000200 <gemm4x_spill>:
 200: sub $0x120, %rsp
 204: vmovdqu64 0x40(%rsp), %zmm0
 208: mov 0x8(%rbp),%rax
 20c: jne 204 <gemm4x_spill+0x4>
"""


def test_loop_counts_and_frame():
    clean, spill = checker.parse_disassembly(SNIPPET)
    assert clean["stack_frame_bytes"] == 128
    assert clean["total_stack_refs"] == {"vector": 1, "scalar": 0}
    assert clean["inner_loop_stack_refs"] == {"vector": 0, "scalar": 0}
    assert spill["stack_frame_bytes"] == 288
    assert spill["inner_loop_stack_refs"] == {"vector": 1, "scalar": 1}
    assert spill["zmm_regs_used"] == 1
    assert spill["instruction_count"] == 4


def test_json_and_threshold(tmp_path, capsys):
    destination = tmp_path / "audit.json"
    with patch.object(checker.subprocess, "run") as run:
        run.return_value.stdout = SNIPPET
        assert checker.main(["--binary", "binary", "--json-out", str(destination),
                             "--max-inner-spills", "0"]) == 1
    report = json.loads(destination.read_text())
    assert report["symbol_count"] == 2
    assert report["symbols"][1]["inner_loop_stack_refs"]["vector"] == 1
    assert "gemm4x_spill" in capsys.readouterr().out
