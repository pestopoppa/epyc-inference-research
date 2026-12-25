"""Offline regression checks for the TD-14 acceptance runner."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve()
RUNNER_DIR = next(
    folder for folder in (HERE.parent, HERE.parent.parent / "scripts/benchmark/td14_option_descriptions")
    if (folder / "run_td14_option_descriptions.py").is_file()
)
sys.path.insert(0, str(RUNNER_DIR))

import run_td14_option_descriptions as td14

# isort: split
from src.typed_decisions.native import build_native_prompt
from src.typed_decisions.runner import _build_catalog


@pytest.fixture(scope="module")
def items():
    return td14.load_items()


def test_frozen_dataset(items):
    assert len(items) == len({item["id"] for item in items}) == 240
    assert sum(item["label"] for item in items) == 80
    assert {kind: sum(item["kind"] == kind for item in items)
            for kind in ("change", "restate", "other")} == dict.fromkeys(("change", "restate", "other"), 80)


@pytest.mark.parametrize("order", td14.ORDERS)
@pytest.mark.parametrize("render", [_build_catalog, lambda qs: build_native_prompt(td14.STATE, qs)])
def test_description_rendering(items, order, render):
    item = items[0]
    before = td14.make_question(item, "undescribed", order)
    after = td14.make_question(item, "described", order)
    expected = tuple(item["check"][field] for field in
                     (("yes_if", "no_if") if order == "AB" else ("no_if", "yes_if")))
    assert before.options == after.options == ("A", "B")
    assert before.option_descriptions == ()
    assert after.option_descriptions == expected
    assert before.text == after.text + "\n" + "\n".join(
        f"{key}: {desc}" for key, desc in zip(after.options, expected)
    )
    inline = render([before])
    catalogue = render([after])
    assert "candidate description [" not in inline
    for key, desc in zip(after.options, expected):
        assert f"candidate description [{key}]: {desc}" in catalogue
        assert f"{key}: {desc}" in inline


def test_stubbed_two_server_run(items):
    by_id = {item["id"]: item for item in items}
    calls = []

    def stub(client, *, state, questions, role, mode):
        assert state == td14.STATE and role == td14.ROLE
        calls.append((client, mode, tuple(q.id for q in questions), bool(questions[0].option_descriptions)))
        decisions = []
        for question in questions:
            item = by_id[question.id]
            yes = item["check"]["yes_if"]
            mapping = question.option_descriptions or (question.text.splitlines()[-2][3:],)
            yes_key = "A" if mapping[0] == yes else "B"
            score = 0.8 if item["label"] else 0.2
            probs = {key: score if key == yes_key else 1 - score for key in ("A", "B")}
            decisions.append(SimpleNamespace(question_id=question.id, probabilities=probs))
        return SimpleNamespace(decisions=decisions)

    endpoints = ["http://127.0.0.1:8001", "http://127.0.0.1:8002"]
    scores = td14.collect(items, endpoints, 4, run_fn=stub, client_factory=str)
    assert len(calls) == 240
    assert {client for client, *_ in calls} == set(endpoints)
    for batch in {batch for _, _, batch, _ in calls}:
        paired = [(client, mode, described) for client, mode, ids, described in calls if ids == batch]
        assert len({client for client, _, _ in paired}) == 1
        assert all(sum((m, d) == (mode, desc) for _, m, d in paired) == 2
                   for mode in td14.MODES for desc in (False, True))
    report = td14.analyze(items, scores, n_boot=8, seed=14)
    for arm in report.values():
        assert arm["no_harm_pass"]
        for variant in td14.VARIANTS:
            for view in arm[variant].values():
                assert view["n_items"] == view["answered"] == 240
                assert view["accuracy"] == view["auroc"] == 1
                assert view["brier"] == pytest.approx(0.04)
                assert view["ece"] == pytest.approx(0.2)
                assert view["order_disagree"] == {"n": 240, "disagree": 0, "rate": 0}
                assert all(row["accuracy"] == 1 for row in view["per_kind"].values())


def test_mcnemar_and_paired_bootstrap():
    assert td14.mcnemar(1, 7) == {
        "b_undescribed_only": 1, "c_described_only": 7, "p_two_sided": 18 / 256,
    }
    assert td14.mcnemar(0, 0)["p_two_sided"] == 1
    assert td14.mcnemar(7, 1)["p_two_sided"] == 18 / 256
    assert td14.auroc([0.5, 0.5], [0, 1]) == 0.5
    ci = td14.paired_bootstrap([1, 0], [0, 1], [0, 1], n_boot=200, seed=14)
    assert ci["delta_acc"] == {"point": 1, "lo": 1, "hi": 1, "reps": 200}
    assert ci["delta_brier"] == {"point": -1, "lo": -1, "hi": -1, "reps": 200}
    assert 0 < ci["delta_auroc"]["reps"] < 200
    assert all(ci["delta_auroc"][field] == 1 for field in ("point", "lo", "hi"))
    assert td14.percentile([0, 1], 0.025) == 0.025


def test_missing_answers_and_order_disagreement():
    items = [{"id": "p", "label": 1, "kind": "change"}, {"id": "n", "label": 0, "kind": "change"}]
    scores = {cell: {"p": 0.9, "n": 0.2} for cell in td14.CELLS}
    scores["native", "described", "BA"] = {"p": 0.3}
    arm = td14.analyze(items, scores, n_boot=20, seed=14)["native"]
    view = arm["described"]["averaged"]
    assert view["n_items"] == 2 and view["answered"] == 1
    assert view["order_disagree"] == {"n": 1, "disagree": 1, "rate": 1}
    assert view["auroc"] is None
    assert arm["paired"]["averaged"]["paired_answered"] == 1
    assert not arm["no_harm_pass"]


def test_pii_and_rounding(tmp_path):
    out = tmp_path / "report.json"
    td14.write_report(out, {"nested": (0.123456789, {"other": -0.987654321}), "count": 240})
    clean = out.read_text()
    assert json.loads(clean) == {"nested": [0.123457, {"other": -0.987654}], "count": 240}
    assert not td14.PII.search(clean)
    for length in (12, 19):
        with pytest.raises(ValueError, match="PII"):
            td14.write_report(out, {"nested": ["123456" + "7" * (length - 6)]})
        assert out.read_text() == clean
    for length in (11, 20):
        assert not td14.PII.search("7" * length)
    for source in (Path(__file__), Path(td14.__file__)):
        assert not td14.PII.search(source.read_text())


def test_dry_run_without_inference(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run attempted inference")

    monkeypatch.setattr(td14, "collect", forbidden)
    out = tmp_path / "dry.json"
    assert td14.main(["--dry-run", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["n_items"] == 240
    assert "8 cells" in capsys.readouterr().out


def test_local_urls():
    assert td14.local_urls("http://127.0.0.1:9001/, http://localhost:9002") == [
        "http://127.0.0.1:9001", "http://localhost:9002",
    ]
    with pytest.raises(ValueError):
        td14.local_urls("http://127.0.0.1:9001,http://example.com:9002")
