"""Original GLM request transport; HTTP observations are fixtures, never a model run."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from unittest import mock
import threading

import pytest

from . import planned_serving as ps, resolved_recipe as rr, serving
from ..loop_test_support.planned_serving_fixtures import _prompts
from ..loop_test_support.resolved_recipe_fixtures import BUILD
from ..loop_test_support.serving_residency_fixtures import _proof, _sampler_class
from ..loop_test_support.glm_frozen_requests_fixtures import (
    _request,
    _manifest,
    _recipe,
    _canonical_launch,
)


def test_exact_token_request_roundtrip_immutable_and_legacy_unchanged():
    request = _request()
    assert len(request["prompt"]) == 2029 and request["seed"] == 42
    manifest = _manifest(request)
    expected = ps._canonical(request)
    assert manifest.requests(("glm-fixed2029",), _recipe()) == (("glm-fixed2029", expected),)
    assert "top_p" not in json.loads(expected)
    assert ps.FrozenPromptManifest.from_dict(manifest.to_dict()) == manifest
    request["prompt"][0] = 0
    assert manifest.prompts[0].body == expected
    assert isinstance(manifest.prompts[0].prompt, tuple)
    old = _prompts(serving.Recipe("old-gpu", "/m", temperature=0.6))
    assert old.schema == ps.PROMPT_SCHEMA
    assert ps.FrozenPromptManifest.from_dict(old.to_dict()).to_dict() == old.to_dict()
    assert not any(key in json.loads(old.prompts[0].body)
                   for key in ("seed", "stream", "return_tokens", "ignore_eos"))
    with pytest.raises(ps.PlannedServingError):
        _manifest(_request(), schema=ps.PROMPT_SCHEMA)
    row = old.to_dict()
    row["prompts"][0]["cache_prompt"] = True
    with pytest.raises(ps.PlannedServingError, match="cache_prompt=false"):
        ps.FrozenPromptManifest.from_dict(row)


@pytest.mark.parametrize("key,value", [
    ("prompt", []), ("prompt", [True]), ("prompt", [-1]), ("prompt", [2 ** 31]),
    ("prompt", [1.5]), ("seed", True), ("seed", -1), ("seed", 2 ** 32),
    ("cache_prompt", 1), ("ignore_eos", 1), ("return_tokens", 1), ("stream", True),
    ("temperature", float("inf")), ("top_p", None), ("unknown", "no"),
])
def test_closed_v2_request_negatives(key, value):
    request = _request()
    request[key] = value
    with pytest.raises((ps.PlannedServingError, ValueError)):
        _manifest(request)


def test_request_identity_covers_cache_seed_tokens_and_workload():
    baseline = _manifest(_request())
    for key, value in (("seed", 43), ("cache_prompt", False), ("prompt", [154822, 154824])):
        request = _request()
        request[key] = value
        changed = _manifest(request)
        assert changed.digest != baseline.digest
        assert changed.prompts[0].request_digest != baseline.prompts[0].request_digest
    with pytest.raises(ps.PlannedServingError, match="workload"):
        baseline.requests(("glm-fixed2029",), replace(_recipe(), n_predict=1))
    row = baseline.to_dict()
    row["prompts"][0]["request"]["seed"] = 43
    with pytest.raises(ps.PlannedServingError, match="request digest"):
        ps.FrozenPromptManifest.from_dict(row)


@pytest.mark.parametrize("flag,value", [("--spec-draft-p-min", "nan"),
    ("--spec-draft-p-min", "-0.1"), ("--spec-draft-p-min", "1.1"),
    ("--spec-draft-p-min", "no"), ("-lv", "-1"), ("-lv", "1.5")])
def test_glm_canonical_flag_values_refuse(flag, value):
    _, original = _canonical_launch(18311)
    argv = list(original.command_argv)
    argv[argv.index(flag) + 1] = value
    with pytest.raises(rr.ResolutionError):
        rr.canonical_recipe_projection(name="bad-glm", command_argv=argv,
                                       topology_prefix=original.topology_prefix)


def test_native_request_byte_bound_and_legacy_row_cannot_smuggle_options(monkeypatch):
    from . import native_server_response
    monkeypatch.setattr(native_server_response, "MAX_REQUEST_BYTES", 64)
    with pytest.raises(ps.PlannedServingError, match="bounded|bound"):
        _manifest(_request())
    old = _prompts(serving.Recipe("old-gpu", "/m", temperature=0.6)).to_dict()
    old["prompts"][0]["seed"] = 42
    with pytest.raises(ps.PlannedServingError, match="unknown"):
        ps.FrozenPromptManifest.from_dict(old)


def test_actual_http_payload_and_cpu_depth3_launch_unchanged(monkeypatch):
    received = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"stop": True, "tokens": [42],
                "timings": {"predicted_n": 512, "predicted_per_second": 9.0}}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    seen = {}
    class Process:
        pid = 4321
        def poll(self):
            return None

        def terminate(self):
            seen["terminated"] = True

        def wait(self, timeout):
            return 0

    def popen(argv, **kwargs):
        seen["argv"], seen["env"] = argv, kwargs["env"]
        return Process()

    try:
        port = server.server_address[1]
        recipe, resolved = _canonical_launch(port)
        manifest = _manifest(_request())
        requests = manifest.requests(("glm-fixed2029",), recipe)
        # The in-process HTTP fixture has no launched child socket identity.
        monkeypatch.setattr(serving, "require_free_port", lambda *_a, **_k: None)
        monkeypatch.setattr(serving, "ServerPortOwner", lambda *_a, **_k: mock.Mock())
        monkeypatch.setattr(serving.subprocess, "Popen", popen)
        monkeypatch.setattr(serving.residency, "Sampler", _sampler_class(_proof(peak=0, median=0, kfd=0)))
        monkeypatch.setattr(serving, "verify_env_readback", lambda *_a, **_k: None)
        ledger, observations = [], []
        assert serving._measure_once(recipe, BUILD, port, resolved_recipe=resolved,
            frozen_requests=requests, observation=ledger, evidence=observations) == 9.0
        assert received == [requests[0][1], requests[0][1]]  # original warmup then measurement
        argv = seen["argv"]
        assert argv == list(resolved.argv)
        for flag, value in (("-ngl", "0"), ("--device", "none"), ("-t", "48"),
                            ("-np", "1"), ("--spec-type", "draft-mtp"),
                            ("--spec-draft-n-max", "3"), ("--spec-draft-p-min", "0")):
            assert argv[argv.index(flag) + 1] == value
        assert argv[:6] == ["numactl", "--interleave=all", "--", "taskset", "-c", "0-95"]
        assert "--no-mmap" in argv and "--no-webui" in argv
        assert "-md" not in argv and seen["terminated"]
        request_rows = ledger[0]["requests"]
        assert [row["phase"] for row in request_rows] == ["warmup", "measurement"]
        assert all(row["request_sha256"] == manifest.prompts[0].request_digest for row in request_rows)
        assert observations[0]["gpu_residency"] == serving.RESIDENCY_NOT_APPLICABLE
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()
