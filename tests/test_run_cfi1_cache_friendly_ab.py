import asyncio
import json

import pytest

import run_cfi1_cache_friendly_ab as cfi


@pytest.fixture
def pool(tmp_path):
    entries = [
        {"id": "a", "prompt": "Name the capital of France.", "context": "Geography quiz.",
         "expected": "Paris", "scoring_method": "exact_match"},
        {"id": "b", "prompt": "Give the number two.", "expected": "2",
         "scoring_method": "exact_match"},
        {"id": "c", "prompt": "Identify the image.", "expected": "Paris",
         "scoring_method": "exact_match", "image_path": "photo.png"},
        {"id": "d", "prompt": "Explain the solution.", "expected": "2",
         "scoring_method": "llm_judge"},
    ]
    path = tmp_path / "pool.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in entries))
    return path


def test_production_formatters(pool, monkeypatch):
    item = cfi.select_items(pool, 1, cfi.SEED)[0]
    monkeypatch.setenv(cfi.reusable_blocks.FLAG_ENV, "original")
    pair = cfi.render_pair(item, cfi.retrieve_context(item, None))
    off, off_blocks = pair["off"]
    on, on_blocks = pair["on"]
    assert off != on
    assert off_blocks == []
    assert cfi.reusable_blocks.BLOCK_OPEN not in off
    assert on.count(cfi.reusable_blocks.BLOCK_OPEN) == len(on_blocks) == 2
    assert {block["kind"] for block in on_blocks} == {"skill", "routing"}
    assert any(block["meets_min"] for block in on_blocks)
    assert off.endswith(item["prompt"]) and on.endswith(item["prompt"])
    assert cfi.os.environ[cfi.reusable_blocks.FLAG_ENV] == "original"


@pytest.mark.parametrize(("method", "expected", "answer", "wrong", "config"), [
    ("exact_match", "Paris", "Paris", "Lyon", {}),
    ("multiple_choice", "B", "B", "A", {"choices": ["Apple", "Banana"]}),
    ("f1", "blue whale", "blue whale", "green lizard", {}),
    ("math_verify", "2", r"\boxed{2}", r"\boxed{7}", {}),
])
def test_deterministic_scoring(method, expected, answer, wrong, config):
    item = {"scoring_method": method, "expected": expected, "scoring_config": config}
    assert [cfi.score(item, answer) for _ in range(2)] == [(True, None)] * 2
    assert [cfi.score(item, wrong) for _ in range(2)] == [(False, None)] * 2


def test_unparseable_answer_counts_as_incorrect():
    item = {"scoring_method": "multiple_choice", "expected": "B"}
    correct, error = cfi.score(item, "I cannot decide.")
    assert correct is False
    assert "answer_parse_failed" in error


def test_checkpoint_crash_resume(pool, tmp_path, monkeypatch):
    path = tmp_path / "trials.jsonl"
    args = cfi.parse_args(["--dry-run", "--pool", str(pool), "--n-items", "2",
                           "--checkpoint", str(path), "--concurrency", "1"])
    original = cfi.run_trial
    calls = []

    async def crash_after_first(*arguments):
        calls.append((arguments[3], arguments[2]["id"]))
        if len(calls) == 2:
            with path.open("ab") as journal:
                journal.write(b'{"run_id":')
            raise RuntimeError("interrupted")
        return await original(*arguments)

    monkeypatch.setattr(cfi, "run_trial", crash_after_first)
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(cfi.run(args))
    interrupted = path.read_bytes()
    receipt = asyncio.run(cfi.run(args))
    assert path.read_bytes().startswith(interrupted)
    assert len(calls) == 5
    assert calls.count(calls[0]) == 1
    assert calls.count(calls[1]) == 2
    assert len(receipt["trials"]) == 4
    with cfi.checkpoint(path) as (rows, _):
        assert len(rows) == 4
    assert asyncio.run(cfi.run(args))["trials"] == receipt["trials"]
    assert len(calls) == 5


def test_dry_run_receipt(pool, tmp_path, monkeypatch):
    async def fail_if_called(*args, **kwargs):
        pytest.fail("dry-run attempted an HTTP request")

    monkeypatch.setattr(cfi.httpx.AsyncClient, "post", fail_if_called)
    out = tmp_path / "receipt.json"
    cfi.main(["--dry-run", "--pool", str(pool), "--n-items", "2", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["schema"] == "epyc.memory.cfi1_cache_friendly_ab.v1"
    assert data["dry_run"] is True
    assert data["n_items"] == 2
    assert {row["item_id"] for row in data["trials"]} == {"a", "b"}
    assert [row["arm"] for row in data["trials"]] == ["off", "on", "on", "off"]
    assert data["delta_pp"] == 0
    assert data["mcnemar_discordants"] == {"off_only": 0, "on_only": 0}
    assert data["wall_s"] >= 0
    for arm in data["arms"].values():
        assert arm["mean_turns"] == 1
        assert arm["mean_total_tokens"] == arm["mean_prompt_tokens"] + arm["mean_completion_tokens"]
    assert data["arms"]["off"]["reusable_blocks"]["n_blocks"] == 0
    assert data["arms"]["on"]["reusable_blocks"] == {
        "n_blocks": 4, "meets_min_frac": 0.5, "byte_identical_prefix_reuse_rate": 0.5,
    }
