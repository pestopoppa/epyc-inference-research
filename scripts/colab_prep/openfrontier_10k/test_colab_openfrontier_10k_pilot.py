import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from run_colab_openfrontier_10k_pilot import (
    RECEIPT,
    canonical,
    manifest,
    metrics,
    screen,
    sealed_split,
    synthetic_rows,
)


def test_preserves_full_assistant_message():
    row = next(synthetic_rows())
    content = "<think>\n  Compute café + 1.\n\nThen verify.\n</think>\n\nSolution."
    row["messages"][-1]["content"] = content
    filtered, reason = screen(row)
    assert reason is None
    assert filtered["messages"][-1]["content"] == content
    row.update(reasoning="")
    row["messages"][-1]["content"] = "Direct answer."
    assert screen(row)[0]["messages"][-1]["content"] == "Direct answer."


@pytest.mark.parametrize("failure", [
    "sandbox timed out", "CUDA out of memory", "OOMKilled", "container crashed",
    "Connection refused", "HTTP/1.1 503", "HTTP 502 Bad Gateway",
    "ModuleNotFoundError", "empty trace", "",
])
def test_excludes_infra_failure(failure):
    row = next(synthetic_rows())
    row["messages"][-1]["content"] = f"<think>{failure}</think>\nNo output." if failure else ""
    assert screen(row) == (None, "infra_failure" if failure else "empty_trace")


def test_excludes_malformed_and_out_of_scope():
    row = next(synthetic_rows())
    row["messages"][-1]["content"] = "<think>unfinished"
    assert screen(row) == (None, "malformed_think")
    row["domain"] = "cyber"
    assert screen(row) == (None, "outside_pilot_domains")


def test_seal_is_stable_and_prompt_disjoint():
    rows = [screen(row)[0] for row in synthetic_rows()]
    duplicate = {**rows[0], "id": "duplicate"}
    train, holdout = sealed_split([*rows, duplicate], 4, 4612)
    assert (train, holdout) == sealed_split(reversed([*rows, duplicate]), 4, 4612)
    assert len(holdout) == 4
    assert len(train) == 20
    def prompt(row):
        return row["messages"][-2]["content"]

    assert {prompt(row) for row in train}.isdisjoint(prompt(row) for row in holdout)
    first = hashlib.sha256(canonical(manifest(holdout, 4612))).hexdigest()
    changed = [{**holdout[0], "source": "other"}, *holdout[1:]]
    assert first != hashlib.sha256(canonical(manifest(changed, 4612))).hexdigest()


def test_exact_reishi_micro_average():
    score = metrics([(math.log(2) * 2, len("é".encode())), (math.log(2) * 4, 10)])
    assert score["nll_sum"] == pytest.approx(6 * math.log(2))
    assert score["byte_count"] == 12
    assert score["nats_per_byte"] == pytest.approx(math.log(2) / 2)
    assert score["bits_per_byte"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        metrics([(float("nan"), 1)])
    with pytest.raises(ValueError):
        metrics([(1, 0)])


def test_dry_run_cli(tmp_path):
    script = Path(__file__).with_name("run_colab_openfrontier_10k_pilot.py")
    subprocess.run([sys.executable, str(script), "--dry-run", "--output-dir", str(tmp_path)],
                   capture_output=True, check=True)
    receipt = json.loads((tmp_path / RECEIPT).read_text())
    seal = (tmp_path / "holdout_manifest.json").read_bytes()
    assert receipt["status"] == "complete"
    assert receipt["dry_run"] is True
    assert receipt["decision"] == "NO_GO"
    assert receipt["holdout_sha256"] == hashlib.sha256(seal).hexdigest()
    assert len(json.loads(seal)["rows"]) == 4
    assert receipt["synthetic_metrics"]["bits_per_byte"] == 1
