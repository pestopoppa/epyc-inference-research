import json
from decimal import Decimal

import pytest

import run_cj20_endless_terminals_transfer as runner


def test_parse_final_perplexity():
    assert runner.parse_ppl("[24] 3.14\nFinal estimate: PPL = 3.14159 +/- 2.5e-2") == (
        Decimal("3.14159"), Decimal("0.025"),
    )
    with pytest.raises(ValueError, match="Missing final"):
        runner.parse_ppl("[24] 3.14")


def test_deltas_and_transfer_ratio():
    def estimates(base, q4, q8):
        return {key: (Decimal(value), Decimal("0.01"))
                for key, value in zip(runner.MODELS, (base, q4, q8), strict=True)}

    results = {
        "endless_terminals_id": estimates("10", "8", "7.9"),
        "tb20_sound": estimates("20", "18", "18.5"),
    }
    changes, ratio = runner.deltas(results)
    assert changes["endless_terminals_id"] == {
        "sft_q4_minus_base": -2, "sft_q8_minus_base": -2.1,
        "sft_q8_minus_sft_q4": -0.1, "sft_q4_rel_gain": 0.2,
    }
    assert ratio == 0.5
    results["endless_terminals_id"] = estimates("10", "10", "10")
    assert runner.deltas(results)[1] is None


def test_seeded_corpora(tmp_path):
    endless = []
    for index in range(55):
        task = tmp_path / f"task_{index:02}"
        task.mkdir()
        (task / "instruction.md").write_text(f"Instruction {index}")
        endless.append(task)
    tb20 = []
    for name in ("sound", "unsound"):
        task = tmp_path / name
        (task / "solution").mkdir(parents=True)
        (task / "instruction.md").write_text(f"Instruction {name}")
        (task / "solution/solve.sh").write_text(f"Solution {name}")
        tb20.append(task)
    pool = tmp_path / "pool.jsonl"
    rows = [{"id": str(i), "suite": "general", "prompt": "Prompt", "expected": "Answer"}
            for i in range(90)]
    rows.append({"id": "terminal", "suite": "terminal_bench", "prompt": "X", "expected": "Y"})
    pool.write_text("\n".join(map(json.dumps, rows)))
    paths, first = runner.build_corpora(tmp_path, endless, tb20, {"unsound"}, pool)
    _, second = runner.build_corpora(tmp_path, endless[::-1], tb20[::-1], {"unsound"}, pool)
    assert first == second
    assert [entry["count"] for entry in first.values()] == [50, 2, 1, 80]
    assert first["tb20_sound"]["ids"] == ["sound"]
    assert "Solution unsound" in paths["tb20_full"].read_text()
    assert "Solution unsound" not in paths["tb20_sound"].read_text()
    assert "Prompt\n\nAnswer" in paths["general_retention"].read_text()
    assert "terminal" not in first["general_retention"]["ids"]


def test_evaluate_pins_cpu_and_parses_chunk_count(tmp_path, monkeypatch):
    def execute(command, *, env, stdout, stderr, check):
        assert command == [
            "nice", "-n", "19", "taskset", "-c", "28-31", str(runner.BINARY),
            "-t", "4", "-c", "512", "--chunks", "24", "-ngl", "0",
            "-m", "model", "-f", "corpus",
        ]
        assert env["HIP_VISIBLE_DEVICES"] == "-1"
        assert stderr == runner.subprocess.STDOUT and check
        stdout.write("perplexity: calculating perplexity over 12 chunks\n")
        stdout.write("Final estimate: PPL = 2.50 +/- 0.12\n")

    monkeypatch.setattr(runner.subprocess, "run", execute)
    assert runner.evaluate("model", "corpus", tmp_path / "run.log") == (
        (Decimal("2.50"), Decimal("0.12")), 12,
    )
