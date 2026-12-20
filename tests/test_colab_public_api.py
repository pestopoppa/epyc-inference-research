import importlib.util
import json
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_public_api.py"
_s = importlib.util.spec_from_file_location("colab_public_api", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


class R:
    def __init__(self, data):
        self.data, self.content = data, b"x"

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class Sess:
    def __init__(self, posts=(), gets=()):
        self.posts, self.gets, self.calls = list(posts), list(gets), []

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        return R(self.posts.pop(0))

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return R(self.gets.pop(0))

    def delete(self, url, **kw):
        self.calls.append(("DELETE", url, kw))
        return R({})


URL = "https://8080-gpu-g4-s-abc123-c.us-east1.prod.r.colab.dev"
OK = {"done": True, "response": {"name": "runtimes/r-1", "expireTime": "T",
      "connectionInfo": {"url": URL, "token": "tok"}}}


@pytest.mark.parametrize("s,exp", [
    ("G4", ("VARIANT_GPU", "G4", "SHAPE_STANDARD")),
    ("A100-HM", ("VARIANT_GPU", "A100", "SHAPE_HIGHMEM")),
    ("h100", ("VARIANT_GPU", "H100", "SHAPE_STANDARD")),
    ("L4", ("VARIANT_GPU", "L4", "SHAPE_STANDARD")),
    ("T4", ("VARIANT_GPU", "T4", "SHAPE_STANDARD")),
    ("CPU", ("VARIANT_CPU", "NONE", "SHAPE_STANDARD")),
])
def test_parse(s, exp):
    assert m.parse_gpu_spec(s) == exp


def test_parse_bad():
    with pytest.raises(ValueError):
        m.parse_gpu_spec("V100")


def test_endpoint_extraction():
    assert m.endpoint_from_url(URL) == "gpu-g4-s-abc123"
    assert m.endpoint_from_url(
        "https://8080-gpu-l4-s-ass1b0-3v7jagxle2zo6-b.asia-southeast1.prod.r.colab.dev"
    ) == "gpu-l4-s-ass1b0-3v7jagxle2zo6"


def test_create_multi_poll():
    s = Sess(posts=[{"name": "operations/o1"}],
             gets=[{"name": "operations/o1"}, OK])
    rt = m.create_runtime(s, "proj", "G4")
    assert rt["endpoint"] == "gpu-g4-s-abc123" and rt["token"] == "tok"
    assert rt["runtime_name"] == "runtimes/r-1"
    post = s.calls[0]
    assert "runtimes?runtimeId=r-" in post[1] and "requestId=" in post[1]
    assert post[2]["headers"]["x-goog-user-project"] == "proj"
    assert post[2]["json"]["runtimeSpec"]["accelerator"] == "G4"
    assert s.calls[1][1].endswith("operations/o1:wait?timeout=30s")


def test_explicit_endpoint():
    ok = {"done": True, "response": {"connectionInfo": {"endpoint": "e", "url": URL}}}
    assert m.create_runtime(Sess(posts=[ok]), "p", "T4")["endpoint"] == "e"


def test_max_polls():
    s = Sess(posts=[{"name": "o"}], gets=[{"name": "o"}] * 5)
    with pytest.raises(RuntimeError, match="polls"):
        m.create_runtime(s, "p", "G4", max_polls=2)


def test_fallback_g4_to_a100hm():
    s = Sess(posts=[{"name": "o1"}, {"name": "o2"}],
             gets=[{"done": True, "error": {"code": 8}}, OK])
    rt = m.provision_with_fallback(s, "p")
    assert rt["spec"] == "A100-HM"
    assert s.calls[2][2]["json"]["runtimeSpec"]["shape"] == "SHAPE_HIGHMEM"


def test_fallback_all_fail():
    s = Sess(posts=[{"done": True, "error": {"code": 8}}] * 2)
    with pytest.raises(RuntimeError, match="all GPU specs failed"):
        m.provision_with_fallback(s, "p")


def test_list_and_delete():
    s = Sess(gets=[{"runtimes": []}])
    assert m.list_runtimes(s, "p") == {"runtimes": []}
    assert s.calls[0][1] == "https://colaboratory.googleapis.com/v1beta/runtimes"
    m.delete_runtime(s, "p", "runtimes/r-1")
    assert s.calls[1][:2] == (
        "DELETE", "https://colaboratory.googleapis.com/v1beta/runtimes/r-1?allowMissing=true")


def test_cli_parse_and_stop(tmp_path, monkeypatch):
    monkeypatch.delenv("COLAB_QUOTA_PROJECT", raising=False)
    a = m.build_parser().parse_args(
        ["provision", "--name", "n", "--config", "c", "--gpu-order", "G4"])
    assert a.quota_project == m.DEFAULT_QUOTA_PROJECT and a.gpu_order == "G4"
    cfg = tmp_path / "s.json"
    m.sidecar_path(cfg).write_text(json.dumps(
        {"runtime_name": "runtimes/r-9", "quota_project": "qp"}))
    s = Sess()
    assert m.main(["stop", "--config", str(cfg)], sess=s) == 0
    assert "runtimes/r-9?allowMissing=true" in s.calls[0][1]
    assert s.calls[0][2]["headers"]["x-goog-user-project"] == "qp"
    assert m.main(["stop"], sess=s) == 2
