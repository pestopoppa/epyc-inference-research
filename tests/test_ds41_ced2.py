import copy
import math
import re
import sys
from collections import Counter

import pytest

from scripts.benchmark import ds41_ced2_run as runner
from scripts.benchmark.ds41_ced2_build_manifests import LENGTHS, ROOT, canonical, digest, read_manifest
from scripts.benchmark.ds41_ced2_run import (
    ARMS,
    TIMEOUT,
    assemble,
    coherent,
    counts,
    evaluate,
    exact_score,
    failure,
    kl_top1,
    observe,
    paired_ci,
    server_command,
)


def test_frozen_manifests(tmp_path):
    manifests = [
        read_manifest(ROOT / f"ds41_ced2_{name}_manifest.json")
        for name in ("dev", "holdout")
    ]
    keys = []
    answers = []
    for manifest in manifests:
        claimed = manifest.pop("sha256")
        assert digest(manifest) == claimed
        items = manifest["items"]
        assert len(items) == 38
        assert Counter(item["group"] for item in items if item["kind"] == "short") == {
            "hellaswag": 12,
            "arc_challenge": 12,
        }
        (teacher,) = (item for item in items if item["kind"] == "teacher")
        assert (
            teacher["length"],
            teacher["resume_offset"],
            teacher["resume_suffix"],
        ) == (
            8192,
            4096,
            2048,
        )
        (coherence,) = (item for item in items if item["kind"] == "coherence")
        assert coherence["length"] == 8192
        passkeys = [item for item in items if item["kind"] == "passkey"]
        assert [item["anchors"][0][0] for item in passkeys] == [20, 76, 20, 76]
        keys.append(
            {digest({k: v for k, v in item.items() if k != "id"}) for item in items}
        )
        answers.append({item["answer"] for item in items if item["kind"] == "passkey"})
        for size in LENGTHS:
            assert sorted(
                i["kind"]
                for i in items
                if i.get("length") == size and i["kind"] in {"passkey", "vt", "mhqa"}
            ) == ["mhqa", "passkey", "vt"]
        assert len(answers[-1]) == 4
    assert keys[0].isdisjoint(keys[1]) and answers[0].isdisjoint(answers[1])
    tampered = tmp_path / "manifest.json"
    tampered.write_bytes(canonical(manifests[0] | {"sha256": "0" * 64}))
    with pytest.raises(ValueError):
        read_manifest(tampered)


def test_kl_top_one():
    base = {"a": math.log(0.6), "b": math.log(0.3)}
    arm = {"a": math.log(0.2), "b": math.log(0.5)}
    expected = 0.6 * math.log(3) + 0.3 * math.log(0.6) + 0.1 * math.log(1 / 3)
    kl, agreement = kl_top1(base, arm)
    assert kl == pytest.approx(expected)
    assert not agreement
    assert kl_top1(base, base) == (0, True)
    kl, _ = kl_top1(
        {"a": math.log(0.6), "x": math.log(0.3)},
        {"a": math.log(0.6), "y": math.log(0.3)},
    )
    assert kl == 0


def test_paired_ci():
    assert paired_ci([1, 0, 1], [1, 0, 1]) == [0, 0, 0]
    assert paired_ci([1, 1, 1], [0, 0, 0]) == [-1, -1, -1]
    result = paired_ci([1, 1, 0, 0] * 5, [0, 1, 1, 0] * 5)
    assert result[1] < result[0] == 0 < result[2]


@pytest.mark.parametrize("answer", ["245689", "opal11", "bay03"])
def test_stripped_exact_scoring(answer):
    assert exact_score(f" {answer}.\n", answer)
    assert exact_score(f" {answer} !,:;\n", answer)
    assert not exact_score(f"The answer is {answer}.", answer)


def test_option_scoring_and_server_limits():
    assert exact_score(" A.", "A", "short")
    assert exact_score(" A ", "A", "short")
    assert not exact_score("Apple.", "A", "short")
    assert not exact_score("B.", "A", "short")
    command = server_command(18440)
    assert command[command.index("-b") + 1] == "36864"
    assert command[command.index("-ub") + 1] == "512"
    assert TIMEOUT == 420


def test_coherence():
    text = (
        "A local archive keeps handwritten field notes about the valley, its seasonal water levels, "
        "and the farmers who monitor it. Volunteers digitize the records each spring so residents "
        "can compare recent observations with measurements collected decades earlier."
    )
    assert coherent(text, list(range(65)))
    assert not coherent("the hills are green " * 20, list(range(80)))
    assert not coherent(text, list(range(60)) + [23, 24] * 3)
    assert not coherent(text, [1, 2])


class FixtureServer:
    def __init__(self):
        self.last = []

    def tokens(self, text, special=False):
        return ([1] if special else []) + list(text.encode())

    def complete(self, prompt, n, cache=False, probs=False):
        cached = 0
        if cache:
            for old, new in zip(self.last, prompt[:-1]):
                if old != new:
                    break
                cached += 1
        self.last = list(prompt)
        return {
            "timings": {"cache_n": cached},
            "completion_probabilities": [
                {
                    "top_logprobs": [
                        {"id": i, "logprob": math.log(0.18 - 0.01 * i)}
                        for i in range(5)
                    ]
                }
            ],
        }


def test_exact_lengths_and_teacher_trajectory():
    server = FixtureServer()
    item = {
        "kind": "teacher",
        "length": 2048,
        "filler": "abc " * 1024,
        "head": "",
        "tail": "",
        "anchors": [],
        "resume_offset": 1024,
        "resume_suffix": 512,
    }
    server.complete(assemble(server, item)[:512], 1)
    assert len(assemble(server, item)) == 2048
    row = observe(server, item)
    assert counts({"t": row}) == {"ok": 257, "invalid": 0, "timeout": 0}
    assert row["observations"][-1]["cache_n"] == 1024


def test_timeout_and_invalid_counting():
    class DeadServer(FixtureServer):
        def complete(self, *args, **kwargs):
            raise TimeoutError

    item = {
        "kind": "teacher",
        "length": 2048,
        "filler": "abc " * 1024,
        "head": "",
        "tail": "",
        "anchors": [],
        "resume_offset": 1024,
        "resume_suffix": 512,
    }
    row = observe(DeadServer(), item)
    assert counts({"t": row}) == {"ok": 0, "invalid": 256, "timeout": 1}
    assert failure(ValueError()) == "invalid"


def test_selection():
    items = [
        {"id": "p", "kind": "passkey"},
        {"id": "t", "kind": "teacher"},
        {"id": "s", "kind": "short", "group": "ARC"},
        {"id": "c", "kind": "coherence"},
    ]
    ok = {"status": "ok"}
    rows = {
        "p": {"observations": [ok | {"correct": True}]},
        "t": {
            "observations": [
                ok | {"distribution": {"a": math.log(0.8), "b": math.log(0.1)}}
            ]
            * 257
        },
        "s": {"observations": [ok | {"correct": True}]},
        "c": {"observations": [ok | {"coherent": True, "greedy_sha256": "same"}]},
    }
    records = {arm: copy.deepcopy(rows) for arm in ARMS}
    assert evaluate(items, records, ARMS[2:])["candidate"] == "134"
    records["134"]["p"]["observations"][0]["correct"] = False
    assert evaluate(items, records, ARMS[2:])["candidate"] == "256"
    records["256"]["s"]["observations"][0]["correct"] = False
    records["512"]["t"]["observations"][-1] = ok | {
        "distribution": {"a": math.log(0.2), "b": math.log(0.7)}
    }
    assert evaluate(items, records, ARMS[2:])["candidate"] == "2688"
    records["2688"]["p"]["observations"][0]["correct"] = False
    verdict = evaluate(items, records, ARMS[2:])
    assert verdict["exact_only_fallback"] and not verdict["arms"]["2688"]["pass"]
    records["full_A1"]["p"]["observations"][0] = {"status": "timeout"}
    assert evaluate(items, records, ARMS[2:])["status"] == "invalid_controls"
    del records["512"]
    assert evaluate(items, records, ARMS[2:]) == {"status": "incomplete"}


@pytest.mark.parametrize("local_control", [False, True])
def test_holdout_receipt(tmp_path, monkeypatch, local_control):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for split in ("dev", "holdout"):
        manifest = {
            "schema": 1,
            "split": split,
            "items": [
                {"id": f"{split}-00", "kind": "passkey", "prompt": "private text"},
                *[
                    {"id": f"{split}-{i:02}", "kind": "short", "group": "ARC"}
                    for i in range(1, 4)
                ],
            ],
        }
        path = tmp_path / f"ds41_ced2_{split}_manifest.json"
        path.write_bytes(canonical(manifest | {"sha256": digest(manifest)}))
    dev = read_manifest(tmp_path / "ds41_ced2_dev_manifest.json")
    runner.atomic_json(
        tmp_path / "ds41_ced2_dev_receipt.json",
        {
            "manifest_sha256": dev["sha256"],
            "rule": runner.RULE,
            "verdict": {
                "status": "complete",
                "candidate": "134",
                "arms": {"134": {"pass": True}},
                "floor": {"dev-00": {"incorrect": 1}},
                "short_floor_ci95": {"ARC": [-0.333333, -1.0, 0.0]},
            },
        },
    )
    binary = tmp_path / "fake-server"
    binary.write_bytes(b"")
    monkeypatch.setattr(runner, "SERVER", binary)
    monkeypatch.setattr(runner, "SERVER_SHA256", runner.hashlib.sha256(b"").hexdigest())

    launched = []

    def fake_run(arm, port, items, records, save):
        launched.append((arm, port))
        for index, item in enumerate(items):
            records[item["id"]] = {
                "prompt_sha256": digest(item),
                "observations": [
                    {
                        "status": "ok",
                        "correct": arm != "134" or index > 1,
                        "content": "private text",
                        "distribution": {"0": -0.123456789},
                    }
                ],
            }
        save()

    monkeypatch.setattr(runner, "run_arm", fake_run)
    args = ["runner", "--manifest", str(path)]
    if local_control:
        args += ["--arms", "full_A0,full_A1,134"]
    monkeypatch.setattr(sys, "argv", args)
    runner.main()
    assert launched == [
        ("full_A0", 18446),
        *([("full_A1", 18447)] if local_control else []),
        ("134", 18448),
    ]
    text = (tmp_path / "ds41_ced2_holdout_receipt.json").read_text()
    assert "private text" not in text and '"distribution"' not in text
    assert not re.search(r"-?\d+\.\d{7,}", text)
    verdict = runner.json.loads(text)["verdict"]
    assert verdict["status"] == "complete"
    assert verdict["floor_split"] == ("holdout" if local_control else "dev")
    assert verdict["confirmed"] is (not local_control)
    assert verdict["arms"]["134"]["short_delta_ci95"]["ARC"][0] == -0.333333
