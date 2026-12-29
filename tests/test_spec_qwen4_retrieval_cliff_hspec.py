"""Model-free coverage for the locked retrieval and dense KV sweep."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/spec_qwen4_retrieval_cliff_hspec.py"
SPEC = importlib.util.spec_from_file_location("qwen4_cliff_hspec", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
LOCK = "2821d2dd1ba47d9548d3f1413f337455071d561279c738bb1dc993a5746165a1"


@pytest.fixture(scope="module")
def suite():
    return audit.build_prompt_suite()


def unused_capture(*_):
    pytest.fail("the capture adapter was called before validation")


@pytest.mark.parametrize("port", [
    8000, 8070, 8074, 8083, 8090, 8099, 8100, 8102, 8197, 8198, 9000,
    18299, 18400, 0, None, "18300", "http://127.0.0.1:18300", 18300.0, True,
])
def test_firewall_rejects_before_adapter(port):
    with pytest.raises(ValueError, match="experimental MI210 port"):
        audit.run_sweep(port, unused_capture, manifest_sha256=LOCK)


@pytest.mark.parametrize("port", list(range(18300, 18400)))
def test_firewall_accepts_bounded_range(port):
    assert audit.validate_port(port) == port


def test_cli_rejects_port_before_reading_capture(capsys):
    with pytest.raises(SystemExit) as exc:
        audit.main(["audit", "--port", "8083", "--manifest-sha256", LOCK,
                    "--capture", "missing.json"])
    assert exc.value.code == 2
    assert "experimental MI210 port" in capsys.readouterr().err


def test_manifest_lock(suite):
    manifest, prompts = suite
    assert audit.build_prompt_suite() == suite
    assert manifest["manifest_sha256"] == LOCK
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    assert hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest() == LOCK
    assert len(prompts) == len(manifest["prompts"]) == 52
    assert {row["family"] for row in manifest["prompts"]} == {"codebase", "retrieval"}
    assert {row["context_tokens"] for row in manifest["prompts"]} == {8192, 16384, 32768, 65536}
    assert {row["lag_bucket"] for row in manifest["prompts"]} == set(audit.LAG_LABELS)
    for row in manifest["prompts"]:
        prefix = prompts[row["id"]]
        answer = row["answer_tokens"]
        lag = row["lag_tokens"]
        source = row["source_token_index"]
        assert len(prefix) == row["context_tokens"] == row["answer_token_index"] == source + lag
        assert prefix[source:source + len(answer)] == answer
        assert audit.retrieval_distances(prefix, answer) == [lag] * len(answer)
        assert hashlib.sha256(json.dumps(prefix, separators=(",", ":"))
                              .encode()).hexdigest() == row["prompt_sha256"]
    with pytest.raises(ValueError, match="manifest lock"):
        audit.run_sweep(18300, unused_capture, manifest_sha256=LOCK[:9])


def test_lag_boundaries_and_match_precedence():
    assert [audit.lag_bucket(lag) for lag in
            (0, 1023, 1024, 4095, 4096, 16383, 16384, 32767, 32768, 65535, 65536, None)] == [
        "0-1K", "0-1K", "1K-4K", "1K-4K", "4K-16K", "4K-16K", "16K-32K",
        "16K-32K", "32K-64K", "32K-64K", "64K+", "unmatched",
    ]
    with pytest.raises(ValueError, match="lag"):
        audit.lag_bucket(-1)
    # Prefer the older 4-gram over a newer 3-gram, then fall back to 3.
    assert audit.retrieval_distances([1, 2, 3, 4, 9, 2, 3, 4, 1, 2, 3], [4, 8]) == [8, None]
    assert audit.retrieval_distances([1, 2, 3, 9, 1, 2], [3]) == [4]
    assert audit.retrieval_distances([], [4, 4, 4, 4, 4]) == [None, None, None, 1, 1]


def dense_rows(*, bloat=True, speculative=True):
    return [
        {
            "np": np, "cached_tokens_per_sequence": 8192,
            "target_kv_storage_bytes": 10 * np * 8192,
            "drafter_kv_storage_bytes": (11 if bloat else 1) * np * 8192 if speculative else 0,
            "steps": [
                {"drafter_write_bytes": 2 * np if speculative else 0, "target_write_bytes": 18 * np},
                {"drafter_write_bytes": 0, "target_write_bytes": 20 * np},
            ],
        }
        for np in (1, 4, 8)
    ]


def test_dense_storage_and_device_write_accounting():
    profiles = audit.analyze_dense_concurrency(dense_rows())
    for np, profile in profiles.items():
        assert profile["resident_tokens"] == 8192 * np
        assert profile["target_kv_bytes_per_token"] == 10
        assert profile["drafter_kv_bytes_per_token"] == 11
        assert profile["drafter_to_target_kv_ratio"] == 1.10
        assert profile["combined_to_target_kv_ratio"] == 2.10
        assert profile["drafter_write_bytes"] == 2 * np
        assert profile["target_write_bytes"] == 38 * np
        assert [step["drafter_kv_write_share"] for step in profile["steps"]] == [0.1, 0]
        assert profile["drafter_kv_write_share"] == 0.05
    for field in ("drafter_kv_storage_bytes", "target_kv_storage_bytes", "drafter_write_bytes"):
        assert [profiles[np][field] for np in (1, 4, 8)] == [
            profiles[1][field] * np for np in (1, 4, 8)
        ]
    with pytest.raises(ValueError, match="missing dense concurrency"):
        audit.analyze_dense_concurrency(dense_rows()[:2])
    with pytest.raises(ValueError, match="unexpected drafter KV"):
        audit.analyze_dense_concurrency(dense_rows(), speculative=False)
    rows = dense_rows()
    rows[-1]["steps"][0]["drafter_write_bytes"] = float("nan")
    with pytest.raises(ValueError, match="drafter_write_bytes"):
        audit.analyze_dense_concurrency(rows)


@pytest.mark.parametrize(("drop", "ratio", "share", "cliff", "bloat"), [
    (0.25, 1.10, 0.05, "TRIGGER", "TRIGGER"),
    (0.2499, 1.0999, 0.05, "NO_TRIGGER", "NO_TRIGGER"),
    (0.25, 1.10, 0.0499, "TRIGGER", "NO_TRIGGER"),
    (0, 1.12, 0.05, "NO_TRIGGER", "TRIGGER"),
    (0, 1.12, 0.0499, "NO_TRIGGER", "NO_TRIGGER"),
])
def test_trigger_boundaries(drop, ratio, share, cliff, bloat):
    decision = audit.evaluate_triggers(drop, ratio, share)
    assert decision["dspine2_lite"] == cliff
    assert decision["hspec_lite"] == bloat
    assert decision["verdict"] == ("TRIGGER" if "TRIGGER" in (cliff, bloat) else "NO_TRIGGER")
    assert decision["colab_cu_spent"] == 0.0
    assert decision["diagnostic_only"] is True


def test_exact_paired_statistics():
    result = audit.paired_summary([(3, 2), (1, -1), (2, -1)])
    assert result["blocks"] == 3
    assert result["a"]["mean"] == 2 and result["b"]["mean"] == 0
    diff = result["a_minus_b"]
    assert diff["mean"] == 2
    assert diff["sample_stdev"] == 1
    assert diff["spread"] == 2
    assert diff["t_ci95"] == pytest.approx([-0.484137711719546, 4.484137711719546])
    assert diff["bootstrap_ci95"] == pytest.approx([73 / 60, 167 / 60])
    degenerate = audit.paired_summary([(0.25, 0)] * 3)["a_minus_b"]
    assert degenerate["bootstrap_ci95"] == degenerate["t_ci95"] == [0.25, 0.25]


@pytest.mark.parametrize("pairs", [
    [], [(1, 0)] * 2, [(1, 0)] * 4, [(1, 0), (1, 0), (1,)],
    [(1, 0), (1, 0), (1, None)], [(1, 0), (1, 0), None],
    [(1, 0), (1, 0), (float("nan"), 0)], [(1, 0), (1, 0), (0, float("inf"))],
])
def test_paired_statistics_reject_incomplete_or_nonfinite(pairs):
    with pytest.raises(ValueError, match="three complete finite paired blocks"):
        audit.paired_summary(pairs)


def make_capture(suite, *, cliff=True, bloat=True):
    manifest, prompts = suite
    entries = {row["id"]: row for row in manifest["prompts"]}

    def capture(request, inputs):
        row = {field: request[field] for field in
               ("id", "capture_schema", "arm", "port", "manifest_sha256")}
        if request["leg"] == "dense":
            assert inputs == {} and tuple(request["np"]) == (1, 4, 8)
            row["profiles"] = dense_rows(bloat=bloat, speculative=row["arm"] == "dflash2")
            return row
        assert tuple(inputs) == tuple(request["prompt_ids"])
        row["prompts"] = []
        for pid, (prefix, n_predict) in inputs.items():
            entry = entries[pid]
            assert prefix == prompts[pid] and n_predict == len(entry["answer_tokens"])
            long = entry["lag_tokens"] > 2048
            collapse = cliff and long and row["arm"] == "dflash2"
            trace = [
                {"target_token_id": token,
                 "accepted": None if index == n_predict - 1 else not collapse or index == 0}
                for index, token in enumerate(entry["answer_tokens"])
            ]
            row["prompts"].append({"prompt_id": pid, "trace": trace})
        row["drafter_vram"] = [
            {"context_tokens": ctx, "drafter_vram_bytes": 100000 + ctx * (row["arm"] == "dflash2")}
            for ctx in (8192, 16384, 32768, 65536)
        ]
        return row

    return capture


@pytest.mark.parametrize("collapse", [True, False])
def test_full_sweep_acceptance_and_combined_verdict(suite, collapse):
    observed = []
    fixture = make_capture(suite, cliff=collapse, bloat=collapse)

    def capture(request, inputs):
        observed.append((request["leg"], request["block"], request["slot"], request["arm"]))
        return fixture(request, inputs)

    result = audit.run_sweep(18399, capture, manifest_sha256=LOCK)
    expected_arms = {"retrieval": ["dflash2", "mtp", "mtp", "dflash2"],
                     "dense": ["dflash2", "target_only", "target_only", "dflash2"]}
    assert observed == [(leg, block, slot, arm) for leg, arms in expected_arms.items()
                        for block in (1, 2, 3) for slot, arm in enumerate(arms, 1)]
    block = result["blocks"][0]["retrieval"]["dflash2"]
    assert block["short"] == {"accepted": 176, "proposed": 176, "rate": 1.0}
    assert block["long"]["proposed"] == 396
    assert block["long"]["accepted"] == (72 if collapse else 396)
    assert block["by_context"][8192]["lag_buckets"]["1K-4K"]["proposed"] == 66
    assert block["by_context"][65536]["lag_buckets"]["32K-64K"]["proposed"] == 22
    assert block["by_context"][65536]["exact_answers"] == 32
    assert block["drafter_vram_growth_bytes"][65536] == 57344
    assert result["blocks"][0]["retrieval"]["mtp"]["drafter_vram_growth_bytes"][65536] == 0
    assert result["drafter_vram_growth_paired_dflash2_vs_mtp"][65536]["a_minus_b"]["mean"] == 57344
    paired = result["retrieval_paired_dflash2_vs_mtp"]
    assert paired["b"]["mean"] == 0
    assert paired["a_minus_b"]["mean"] == pytest.approx(9 / 11 if collapse else 0)
    dense = result["dense_paired_dflash2_vs_target_only"][8]
    assert dense["drafter_kv_write_share"]["a_minus_b"]["mean"] == 0.05
    assert dense["drafter_to_target_kv_ratio"]["a"]["mean"] == (1.10 if collapse else 0.10)
    assert result["decision"]["verdict"] == ("TRIGGER" if collapse else "NO_TRIGGER")


def test_offline_cli_replays_captures_in_plan_order(suite, capsys, monkeypatch):
    audit.main(["plan", "--port", "18301"])
    requests = json.loads(capsys.readouterr().out)
    manifest, prompts = suite
    inputs = {row["id"]: (prompts[row["id"]], len(row["answer_tokens"]))
              for row in manifest["prompts"]}
    capture = make_capture(suite, cliff=False, bloat=False)
    rows = [capture(request, inputs if request["leg"] == "retrieval" else {})
            for request in reversed(requests)]
    monkeypatch.setattr(Path, "read_text", lambda *_args, **_kwargs: json.dumps(rows))
    audit.main(["audit", "--port", "18301", "--manifest-sha256", LOCK, "--capture", "capture.json"])
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_sha256"] == LOCK
    assert report["decision"]["verdict"] == "NO_TRIGGER"


@pytest.mark.parametrize(("damage", "message"), [
    ("missing_slot", "missing ABBA slot"),
    ("duplicate_slot", "duplicate ABBA slot"),
    ("wrong_arm", "capture arm mismatch"),
    ("wrong_lock", "manifest_sha256 mismatch"),
    ("wrong_port", "capture port mismatch"),
    ("missing_probe", "missing prompt"),
    ("missing_acceptance", "accepted must be"),
    ("missing_long", "missing short or long draft proposals"),
    ("nan_vram", "drafter_vram_bytes"),
])
def test_sweep_fails_closed_on_bad_capture(suite, damage, message):
    manifest, prompts = suite
    requests = audit.build_sweep_plan(18300, manifest)
    inputs = {row["id"]: (prompts[row["id"]], len(row["answer_tokens"]))
              for row in manifest["prompts"]}
    capture = make_capture(suite)
    rows = [capture(request, inputs if request["leg"] == "retrieval" else {}) for request in requests]
    if damage == "missing_slot":
        rows.pop()
    elif damage == "duplicate_slot":
        rows[-1] = rows[0]
    elif damage == "wrong_arm":
        rows[0]["arm"] = "mtp"
    elif damage == "wrong_lock":
        rows[0]["manifest_sha256"] = LOCK[:9]
    elif damage == "wrong_port":
        rows[0]["port"] = 8070
    elif damage == "missing_probe":
        rows[0]["prompts"].pop()
    elif damage == "missing_acceptance":
        rows[0]["prompts"][0]["trace"][0].pop("accepted")
    elif damage == "missing_long":
        for row in (rows[0], rows[3]):
            for prompt in row["prompts"]:
                if int(prompt["prompt_id"].rsplit("-", 1)[1]) > 2048:
                    for event in prompt["trace"]:
                        event["accepted"] = None
    elif damage == "nan_vram":
        rows[0]["drafter_vram"][-1]["drafter_vram_bytes"] = float("nan")
    with pytest.raises(ValueError, match=message):
        audit._audit(requests, rows, manifest, prompts)
