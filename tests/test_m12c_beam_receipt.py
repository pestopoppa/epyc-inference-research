#!/usr/bin/env python3
"""M-12c: BEAM run receipt emission & 8/8 pre-run checklist verification tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
for _p in (BENCH_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import beam_prerun_checklist as bp  # noqa: E402
import beam_scoring as bs  # noqa: E402
import long_context_adapters as lca  # noqa: E402
import results as res_mod  # noqa: E402
import run_benchmark as rb  # noqa: E402
import score_beam_run as sbr  # noqa: E402
import suites as suites_mod  # noqa: E402


def _write_beam_parquet(root: Path, *, roles: tuple[str, ...] = ("user", "assistant")) -> Path:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    probing = {
        ab: [
            {
                "question": f"Q for {ab}",
                "rubric": ["nugget one", "nugget two"]
                if ab != "summarization"
                else [f"n{i}" for i in range(8)],
                "ideal_response": "x" * (1584 if ab == "summarization" else 120),
            }
        ]
        for ab in bs.BEAM_ABILITIES
    }
    chat_turns = [
        {"role": role, "content": f"{role} turn content about project Alpha."}
        for role in roles
    ]
    pq_path = data_dir / "100K-00000-of-00001.parquet"
    table = pa.Table.from_pylist(
        [{"conversation_id": "1", "chat": [chat_turns], "probing_questions": repr(probing)}]
    )
    pq.write_table(table, pq_path)
    return pq_path


def _scored_summary(
    *,
    headline: float = 0.64,
    judge: str = "gemma-4-26B-A4B-it-ORIG-Q8_0",
    reader: str = "Qwen3.6-35B-A3B-Q8_0",
    fold: str = "beam_macro",
    trunc: int = 0,
) -> dict:
    return {
        "fold": fold,
        "headline": headline,
        "judge_model": judge,
        "model_role": reader,
        "truncated_rows": trunc,
    }


def _emit_three_arm_run(
    tmp_path: Path,
    *,
    ds_path: Path,
    ds_sha: str,
    judge_model: str = "gemma-4-26B-A4B-it-ORIG-Q8_0",
    reader_model: str = "Qwen3.6-35B-A3B-Q8_0",
    max_tokens: int = 2048,
    closed_book: bool = False,
    ingest_roles: tuple[str, ...] = ("user", "assistant"),
    chunking: str = "pair_chunk",
    retrieval_budget: int = 10,
    eval_fold: str = "beam_macro",
    headline: float = 0.64,
    trunc: int = 0,
) -> list[dict]:
    prompt_sha = lca.BEAMAdapter.canonical_prompt_sha256(closed_book=closed_book)
    ability_floors = bp.compute_required_min_max_tokens_by_ability()
    arms: list[dict] = []
    for arm in ("full", "rag", "trace"):
        arm_dir = tmp_path / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / f"scored-beam-{arm}.json").write_text(
            json.dumps(
                {
                    "summary": _scored_summary(
                        headline=headline,
                        judge=judge_model,
                        reader=reader_model,
                        fold=eval_fold,
                        trunc=trunc,
                    ),
                    "per_question": [],
                }
            ),
            encoding="utf-8",
        )
        bp.write_beam_run_receipt(
            arm_dir,
            arm=arm,
            reader_model=reader_model,
            judge_model=judge_model,
            max_tokens=max_tokens,
            prompt_sha256=prompt_sha,
            closed_book=closed_book,
            ingest_roles=list(ingest_roles),
            chunking=chunking,
            retrieval_budget=retrieval_budget,
            dataset_path=ds_path,
            dataset_sha256=ds_sha,
            eval_fold=eval_fold,
            required_min_max_tokens_by_ability=ability_floors,
        )
        arms.append(bp.load_arm(arm_dir, arm))
    return arms


def _status_by_item(report: dict) -> dict[int, str]:
    return {item["item"]: item["status"] for item in report["items"]}


def test_launcher_emits_receipt_and_clears_all_8_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    beam_root = tmp_path / "beam_ds"
    pq_path = _write_beam_parquet(beam_root)
    ds_sha = bp.sha256_file(pq_path)

    monkeypatch.setattr(lca, "EVAL_DIR", tmp_path)
    # Point BEAMAdapter default dir via explicit data_dir by patching BEAMAdapter.__init__ default
    orig_init = lca.BEAMAdapter.__init__

    def _patched_init(self, data_dir=None, **kwargs):
        orig_init(self, data_dir=data_dir or beam_root, **kwargs)

    monkeypatch.setattr(lca.BEAMAdapter, "__init__", _patched_init)

    results_dir = tmp_path / "results"
    rm = res_mod.ResultsManager(str(results_dir))

    loaded_arms: list[dict] = []
    judge_model = "gemma-4-26B-A4B-it-ORIG-Q8_0"
    reader_model = "Qwen3.6-35B-A3B-Q8_0"

    for arm in ("full", "rag", "trace"):
        monkeypatch.setenv(lca.BEAM_CONTEXT_MODE_ENV, arm)
        if arm in ("rag", "trace"):
            # Inject deterministic chunks/retriever via TracePairChunkRetriever bypass for trace
            suite = suites_mod._load_adapter_suite("beam") if arm == "rag" else None
            if arm == "trace":
                ad = lca.BEAMAdapter(
                    data_dir=beam_root,
                    split="100K",
                    context_mode="trace",
                    retriever=lambda q, *, conversation_id, top_k: ["chunk"],
                )
                raw_items = list(ad.extract_all())
                suite = suites_mod.Suite(
                    name="beam",
                    version=1,
                    domain="beam",
                    description="beam trace",
                    questions=[],
                    inference_params=dict(ad.inference_params),
                    suite_metadata=ad.build_receipt_context(raw_items),
                )
        else:
            suite = suites_mod._load_adapter_suite("beam")

        assert suite is not None
        run_id = f"run_{arm}"
        receipt_path = rb.maybe_write_beam_run_receipt(
            rm,
            run_id,
            "qwen36_35b_a3b_mtp_q8_local",
            f"/models/{reader_model}.gguf",
            suite,
            dict(suite.inference_params),
        )
        assert receipt_path is not None and receipt_path.is_file()

        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert receipt["schema"] == bp.BEAM_RECEIPT_SCHEMA
        for key in (
            "reader_model",
            "judge_model",
            "max_tokens",
            "prompt_sha256",
            "closed_book",
            "ingest_roles",
            "chunking",
            "retrieval_budget",
            "dataset_path",
            "dataset_sha256",
            "eval_fold",
            "required_min_max_tokens_by_ability",
        ):
            assert key in receipt
        assert receipt["dataset_sha256"] == ds_sha
        assert receipt["ingest_roles"] == ["user", "assistant"]
        assert receipt["required_min_max_tokens_by_ability"]["summarization"] == 1856

        # Propagate via score_beam_run CLI into scored dir (emulates PHASE=judge).
        run_dir = rm.get_run_dir(run_id)
        judged_path = run_dir / f"judged-{arm}.json"
        judged_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "model_role": "qwen36_35b_a3b_mtp_q8_local",
                    "split": "100K",
                    "judge_model": judge_model,
                    "judge_prompt_version": "beam-unified-b2da22ea+question/v1",
                    "context_mode_by_row": {arm: 1},
                    "finish_reason_by_row": {"stop": 1},
                    "truncated_rows": 0,
                    "records": [
                        {
                            "question_id": "beam_100K_1_abstention_0",
                            "ability": "abstention",
                            "nugget_verdicts": [1.0, 1.0],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        scored_dir = tmp_path / "scored" / arm
        scored_path = scored_dir / f"scored-beam-{arm}.json"
        monkeypatch.setattr(
            sys,
            "argv",
            ["score_beam_run.py", str(judged_path), "--out-json", str(scored_path)],
        )
        assert sbr.main() == 0
        loaded = bp.load_arm(scored_dir, arm)
        assert loaded["receipt"]["judge_model"] == judge_model
        loaded_arms.append(loaded)

    report = bp.check_arms(loaded_arms, expected_dataset_sha=ds_sha)
    statuses = _status_by_item(report)
    assert report["cleared"] is True, report
    assert statuses == {i: bp.PASS for i in range(1, 9)}


@pytest.mark.parametrize(
    "bad_item,mutator",
    [
        (1, lambda arms, _: arms[0]["summary"].__setitem__("fold", "rubric_micro")),
        (2, lambda arms, _: arms[1]["receipt"]["ingest"].__setitem__("roles", ["user"])),
        (3, lambda arms, _: arms[0]["receipt"]["reader"].__setitem__("max_tokens", 1024)),
        (4, lambda arms, _: arms[0]["summary"].__setitem__("judge_model", "Qwen3.6-35B-A3B-Q8_0.gguf")),
        (5, lambda arms, _: arms[2]["receipt"]["dataset"].__setitem__("sha256", "0" * 64)),
        (6, lambda arms, _: arms[2]["receipt"]["ingest"].__setitem__("retrieval_budget", 4)),
        (7, lambda arms, _: arms[2]["receipt"]["reader"].__setitem__("closed_book_instruction", True)),
        (8, lambda arms, _: arms[1]["summary"].__setitem__("headline", 0.35)),
    ],
)
def test_violating_any_single_checklist_item_fails_closed_with_attribution(
    tmp_path: Path, bad_item: int, mutator
):
    ds_path = _write_beam_parquet(tmp_path / "ds")
    ds_sha = bp.sha256_file(ds_path)
    arms = _emit_three_arm_run(tmp_path / "runs", ds_path=ds_path, ds_sha=ds_sha)
    mutator(arms, ds_path)

    report = bp.check_arms(arms, expected_dataset_sha=ds_sha)
    statuses = _status_by_item(report)
    assert report["cleared"] is False
    assert statuses[bad_item] == bp.FAIL
    for item_num in range(1, 9):
        if item_num != bad_item:
            assert statuses[item_num] == bp.PASS


def test_item7_prompt_sha256_mismatch_fails_closed(tmp_path: Path):
    ds_path = _write_beam_parquet(tmp_path / "ds")
    ds_sha = bp.sha256_file(ds_path)
    arms = _emit_three_arm_run(tmp_path / "runs", ds_path=ds_path, ds_sha=ds_sha)
    arms[1]["receipt"]["reader"]["prompt_sha256"] = "deadbeef" * 8

    report = bp.check_arms(arms, expected_dataset_sha=ds_sha)
    statuses = _status_by_item(report)
    assert report["cleared"] is False
    assert statuses[7] == bp.FAIL


def test_item5_missing_receipt_sha256_or_missing_file_fails_closed(tmp_path: Path):
    ds_path = _write_beam_parquet(tmp_path / "ds")
    ds_sha = bp.sha256_file(ds_path)
    arms = _emit_three_arm_run(tmp_path / "runs", ds_path=ds_path, ds_sha=ds_sha)
    arms[0]["receipt"]["dataset"]["sha256"] = None

    report = bp.check_arms(arms, expected_dataset_sha=ds_sha)
    assert report["cleared"] is False
    assert _status_by_item(report)[5] == bp.FAIL

    arms2 = _emit_three_arm_run(tmp_path / "runs2", ds_path=ds_path, ds_sha=ds_sha)
    arms2[0]["receipt"]["dataset"]["path"] = str(tmp_path / "absent.parquet")
    report2 = bp.check_arms(arms2, expected_dataset_sha=ds_sha)
    assert report2["cleared"] is False
    assert _status_by_item(report2)[5] == bp.FAIL


def test_score_beam_run_does_not_backfill_missing_historical_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    judged = tmp_path / "judged-rag.json"
    judged.write_text(
        json.dumps(
            {
                "run_id": "legacy",
                "model_role": "qwen",
                "split": "100K",
                "judge_model": "gemma-4-26B-A4B-it-ORIG-Q8_0",
                "records": [
                    {"question_id": "q1", "ability": "abstention", "nugget_verdicts": [1.0]}
                ],
            }
        ),
        encoding="utf-8",
    )
    scored = tmp_path / "out" / "scored-beam-rag.json"
    monkeypatch.setattr(sys, "argv", ["score_beam_run.py", str(judged), "--out-json", str(scored)])
    assert sbr.main() == 0
    assert scored.is_file()
    assert not (scored.parent / "beam_run_receipt.json").exists()


def test_staged_beam_100k_receipt_context_matches_provenance_sha():
    staged = Path("/mnt/raid0/llm/data/eval/beam/data/100K-00000-of-00001.parquet")
    if not staged.is_file():
        pytest.skip("staged BEAM 100K parquet absent")
    ad = lca.BEAMAdapter(data_dir=staged.parent.parent, split="100K", context_mode="full")
    items = ad.extract_all()
    ctx = ad.build_receipt_context(items)
    assert ctx["dataset_sha256"] == bp.PROVENANCE_SHA
    assert ctx["ingest_roles"] == ["user", "assistant"]
    assert ctx["required_min_max_tokens_by_ability"]["summarization"] == 1856
    assert ctx["required_min_max_tokens_by_ability"]["event_ordering"] == 1280
    assert max(ctx["required_min_max_tokens_by_ability"].values()) <= ad.inference_params["max_tokens"]
