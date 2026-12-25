import pytest

import run_loyal_tq1_colab as runner

DIGEST = "ABCDEF0123456789" * 4


@pytest.mark.parametrize("separator, name", [("  ", runner.MODEL), (" *", f"./{runner.MODEL}")])
def test_manifest_exact_entry(separator, name):
    manifest = f"{'0' * 64}  other/{runner.MODEL}\r\n{DIGEST}{separator}{name}\r\n"
    assert runner.parse_sha256sums(manifest) == DIGEST.lower()


@pytest.mark.parametrize(
    "manifest",
    [
        "",
        f"{DIGEST}  {runner.MODEL}.bak",
        f"{DIGEST[:-1]}  {runner.MODEL}",
        f"{DIGEST} {runner.MODEL}",
        f"{DIGEST}  {runner.MODEL}\n{DIGEST} *./{runner.MODEL}",
    ],
)
def test_manifest_rejects_missing_malformed_or_ambiguous_entry(manifest):
    with pytest.raises(ValueError, match="exactly one"):
        runner.parse_sha256sums(manifest)


@pytest.mark.parametrize(
    "kind, expected, good, bad",
    [
        ("words", 3, "one\ttwo\nthree", "one two"),
        ("json", {"color": "blue"}, ' {"color": "blue"} ', '```json\n{"color":"blue"}\n```'),
        ("json", {"color": "blue"}, '{"color":"blue"}', '{"color":"red","color":"blue"}'),
        ("json", ["red", "green"], '["red","green"]', '["green","red"]'),
        ("bullets", 2, "- red\n- blue", "Colors\n- red\n- blue"),
        ("bullets", 2, "- red\n- blue", "- red\n\n- blue"),
        ("forbidden", "sand", "Sandstone cliffs.", "A lot of SAND."),
        ("uppercase", None, "HELLO, 123!", "Hello!"),
        ("lowercase", None, "hello, 123!", "123!"),
        ("phrase", "quiet river", "A quiet river flows.", "The quiet rivers flow."),
        ("phrase", "quiet river", "A quiet river flows.", "A Quiet River flows."),
        ("exact", "Ready.", "\nReady.\n", "Ready. Let's go!"),
    ],
)
def test_constraint(kind, expected, good, bad):
    assert runner.check_constraint(good, kind, expected)
    assert not runner.check_constraint(bad, kind, expected)
    assert not runner.check_constraint(" \n", kind, expected)


def test_scoring_requires_all_checks_for_prompt_credit():
    responses = [""] * 25
    responses[20] = "Ready for launch."
    responses[21] = "A boat floats on water."  # Five words, mixed case.
    scores = runner.score_responses(responses)
    assert scores["strict_prompt_compliance"] == 1 / 25
    assert scores["strict_instruction_compliance"] == 2 / 29
    assert [c["passed"] for c in scores["results"][21]["checks"]] == [True, False]
    with pytest.raises(ValueError):
        runner.score_responses(responses[:-1])


def test_parse_archive_perplexity_output():
    output = (
        "perplexity: calculating perplexity over 16 chunks, n_ctx=512, batch_size=512, n_seq=1\n"
        "[1]19.5000,[2]15.1000,[16]18.2345,\n"
        "Final estimate: PPL = 18.2345 +/- 0.12345\n"
        "llama_perf_context_print: prompt eval time = 2000.00 ms / 8192 tokens "
        "(0.24 ms per token, 4096.00 tokens per second)\n"
        "llama_perf_context_print: eval time = 1.00 ms / 1 runs "
        "(1.00 ms per token, 1000.00 tokens per second)\n"
    )
    assert runner.parse_ppl_kld(output) == {"ppl": 18.2345, "tokens_per_second": 4096}


def test_parse_archive_kld_output():
    output = (
        "Mean PPL(Q)                   :  18.234567 ± 1.234567\n"
        "Mean PPL(base)                :  18.234568 ± 1.234567\n"
        "Mean PPL(Q)/PPL(base)         :   0.999999 ± 0.012345\n"
        "Mean    KLD: +4.2e-05 ± 0.000001\n"
        "Maximum KLD: 0.004001\n"
    )
    assert runner.parse_ppl_kld(output) == {
        "mean_ppl_cuda": 18.234567,
        "mean_ppl_cpu_base": 18.234568,
        "kld_nats": 4.2e-05,
    }


def test_parse_missing_and_nonfinite_final_metrics():
    assert runner.parse_ppl_kld("[16]12.0000,\nMaximum KLD: 0.0000") == {}
    assert runner.parse_ppl_kld("Final estimate: PPL = -nan +/- inf\nMean KLD: inf ± nan") == {
        "ppl": None, "kld_nats": None,
    }


@pytest.mark.parametrize(
    "parity, ppl, kld, compliance, expected",
    [
        (0, 24.999, 0.005, 0.40, "STAGE1_PASS"),
        (0, 24.999, -0.000001, 0.40, "STAGE1_PASS"),
        (1, 24.999, 0.005, 0.40, "DROP"),
        (None, 24.999, 0.005, 0.40, "DROP"),
        (False, 24.999, 0.005, 0.40, "DROP"),
        (0, 25.0, 0.005, 0.40, "DROP"),
        (0, float("nan"), 0.005, 0.40, "DROP"),
        (0, float("inf"), 0.005, 0.40, "DROP"),
        (0, 24.999, 0.005001, 0.40, "DROP"),
        (0, 24.999, None, 0.40, "DROP"),
        (0, 24.999, float("-inf"), 0.40, "DROP"),
        (0, 24.999, 0.005, 0.39, "DROP"),
        (0, 24.999, 0.005, None, "DROP"),
    ],
)
def test_stage_verdict(parity, ppl, kld, compliance, expected):
    assert runner.verdict(parity, ppl, kld, compliance) == expected


def test_failed_fwht_writes_drop_before_download(tmp_path, monkeypatch):
    import json
    import sys

    def fail_parity(_archive, _work, receipt):
        receipt["test_tq1_fwht_parity"] = 1
        raise RuntimeError("test-tq1-fwht-parity exited 1")

    def unexpected_download(*_args):
        pytest.fail("Model download ran after a failing parity test")

    monkeypatch.setattr(sys, "argv", ["runner", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(runner, "build_cuda", fail_parity)
    monkeypatch.setattr(runner, "download_and_inspect", unexpected_download)
    assert runner.main() == 1
    receipt = json.loads((tmp_path / "loyal_tq1_stage1_receipt.json").read_text())
    assert receipt["verdict"] == "DROP"
    assert receipt["test_tq1_fwht_parity"] == 1
    assert receipt["error"]["phase"] == "build_cuda"
