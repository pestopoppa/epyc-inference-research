from pathlib import Path

import pytest

from scripts.benchmark.kvu16h_no_draft_guard import (
    NoDraftIsolationError,
    assert_no_draft_server_isolation,
    scan_bench_runners,
)


@pytest.mark.parametrize("payload", [{"speculative.n_max": 0}, {"speculative": {"n_max": 0}}])
def test_refuses_zero_on_drafted_server(payload):
    with pytest.raises(NoDraftIsolationError, match="dedicated no-draft server"):
        assert_no_draft_server_isolation(payload, server_has_draft=True, arm_name="test")


@pytest.mark.parametrize("payload", [{}, {"speculative.n_max": 3}, {"speculative": {"n_max": 7}}])
def test_drafted_server_allows_nonzero_and_omitted(payload):
    assert_no_draft_server_isolation(payload, server_has_draft=True)


@pytest.mark.parametrize("payload", [{}, {"speculative.n_max": 0}, {"speculative": {"n_max": 0}}])
def test_no_draft_server_allows_zero_and_omitted(payload):
    assert_no_draft_server_isolation(payload, server_has_draft=False)


def test_live_tree_is_guarded():
    root = Path(__file__).resolve().parents[1]
    result = scan_bench_runners(root)
    assert result["runners"]
    assert result["violations"] == []


def test_scanner_rejects_new_unguarded_runner(tmp_path):
    directory = tmp_path / "scripts" / "benchmark"
    directory.mkdir(parents=True)
    (directory / "unsafe.py").write_text('payload = {"speculative.n_max": 0}\n')
    result = scan_bench_runners(tmp_path)
    assert len(result["violations"]) == 1
    assert result["violations"][0]["path"].endswith("unsafe.py")


def test_spec_rng_rejects_before_http(monkeypatch):
    from scripts.benchmark.spec_rng_1_2 import spec_rng_1_2 as runner

    def unexpected(*args, **kwargs):
        pytest.fail("HTTP should not be reached")

    monkeypatch.setattr(runner.urllib.request, "urlopen", unexpected)
    with pytest.raises(ValueError, match="dedicated no-draft server"):
        runner.post(1, runner.main_body(0, runner.ARMS[0], 1), 1)


def test_kpf_client_rejects_both_http_paths(monkeypatch):
    from scripts.benchmark.kpf18 import kpf18_gate

    def unexpected(*args, **kwargs):
        pytest.fail("HTTP should not be reached")

    monkeypatch.setattr(kpf18_gate.urllib.request, "urlopen", unexpected)
    client = kpf18_gate.Client("http://localhost:1")
    body = kpf18_gate.body_for([1], 1, 0, dflash=False)
    with pytest.raises(ValueError, match="dedicated no-draft server"):
        client.complete(body)
    with pytest.raises(ValueError, match="dedicated no-draft server"):
        client.stream(body)
