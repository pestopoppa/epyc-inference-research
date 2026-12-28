import asyncio
import json

import pytest

from run_cs40_speculative_orch import (
    Fake,
    OfflineLoop,
    arm,
    intent_matches,
    main,
    paired_bootstrap,
    suite,
)


@pytest.fixture
def receipt(tmp_path):
    out = tmp_path / "receipt.json"
    assert main(["--dry-run", "--out", str(out)]) == 0
    return json.loads(out.read_text())


def test_steady_hits_and_gains(receipt):
    rows = [row for row in receipt["turns"] if row["kind"] == "steady"]
    assert len(rows) == 12
    for row in rows:
        post, spec = row["post_eot"], row["shanks_partial"]
        assert spec["status"] == "HIT"
        assert spec["launch_relative_to_eot_ms"] < 0
        assert spec["eot_to_first_audio_ms"] < post["eot_to_first_audio_ms"]
        assert len(spec["generations"]) == 1


def test_pivots_cancel_and_account_for_waste(receipt):
    rows = [row["shanks_partial"] for row in receipt["turns"] if row["kind"] == "pivot"]
    assert len(rows) == 6
    for row in rows:
        assert row["status"] == "REFINE"
        assert row["stream_cancelled"]
        assert row["wasted"]["observed_token_ids"] == 6
        assert row["wasted"]["cognition_ms"] == pytest.approx(2240)
        assert len(row["generations"]) == 2
    metrics = receipt["metrics"]
    assert metrics["late_pivot_cancel_rate"] == 1
    assert metrics["wasted_cognition_received_token_ids_total"] == 36
    assert metrics["wasted_cognition_tokens_total"] == 36
    assert metrics["wasted_cognition_tokens_unknown_turns"] == 0
    assert 0 < metrics["wasted_compute_fraction"] < 1


def test_local_does_not_launch(receipt):
    rows = [row for row in receipt["turns"] if row["kind"] == "local"]
    assert len(rows) == 6
    for row in rows:
        for key in ("post_eot", "shanks_partial"):
            assert row[key]["route"] == "LOCAL"
            assert not row[key]["launched"]
            assert row[key]["generations"] == []
    assert receipt["metrics"]["false_launch_rate"] == 0


def test_bootstrap_uses_paired_deltas():
    assert paired_bootstrap([4, 4, 4]) == [4, 4]
    assert paired_bootstrap([-10, 0, 10]) == [-10, 10]
    assert paired_bootstrap([1, 2, 4, 8]) == paired_bootstrap([1, 2, 4, 8])
    with pytest.raises(ValueError):
        paired_bootstrap([])


def test_dry_run_exit_zero_without_http(monkeypatch, capsys):
    def fail(*args, **kwargs):
        pytest.fail("dry-run initialized a live HTTP client")

    monkeypatch.setattr("run_cs40_speculative_orch.httpx.AsyncClient", fail)
    assert main(["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["hit_rate"] == pytest.approx(12 / 18)


def test_intent_rejects_late_constraints_and_entities():
    prefix = "Suggest a weekend itinerary for Rome"
    assert intent_matches(prefix, prefix + " please", .8)
    assert not intent_matches(prefix, prefix + " without museums", .8)
    assert not intent_matches(prefix, prefix + " and Florence", .8)
    assert not intent_matches(prefix, prefix.replace("Rome", "Florence"), .8)


def test_cancel_after_server_finishes_still_discards_answer():
    class FastFake(Fake):
        async def llm(self, prompt, generation):
            generation.reported_tokens = 1
            generation.feed("Answer.")

    async def run():
        backend = FastFake()
        case = suite()[12]
        return await arm(backend, case, await backend.audio(case), True, .8, 5)

    with asyncio.Runner(loop_factory=OfflineLoop) as runner:
        row = runner.run(run())
    assert row["status"] == "REFINE"
    assert not row["stream_cancelled"]
    assert row["wasted"]["reported_completion_tokens"] == 1
