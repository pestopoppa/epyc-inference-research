import copy
import importlib.util
from pathlib import Path

p = Path(__file__).parent.parent / "scripts/analysis/speech_macos_dryrun_preflight.py"
s = importlib.util.spec_from_file_location("pf", p)
pf = importlib.util.module_from_spec(s)
s.loader.exec_module(pf)


def ok_get(url):
    body = '{"data":[{"id":"a"}]}' if "models" in url else '{"status":"ok"}'
    return {"ok": True, "status": 200, "body": body}


def test_defaults_valid():
    assert pf.validate_manifest(pf.DEFAULT_MANIFEST) == []
    assert pf.validate_tunnels(pf.DEFAULT_TUNNELS) == []


def test_mutating_action_rejected():
    m = copy.deepcopy(pf.DEFAULT_MANIFEST)
    m["tasks"][0]["expected_actions"] = ["click"]
    assert pf.validate_manifest(m)
    m["dry_run_only"] = False
    assert pf.validate_manifest(m)


def test_tunnel_rejections():
    c = copy.deepcopy(pf.DEFAULT_TUNNELS)
    c["stt"]["bind"] = "localhost"
    c["stt"]["use_proxy"] = True
    c["allowed_mutating_actions"] = ["click"]
    assert len(pf.validate_tunnels(c)) == 3


def test_receipt_ready_and_blocked():
    assert pf.build_receipt(ok_get)["status"] == pf.STATUS
    bad = pf.build_receipt(lambda u: {"ok": False, "status": None})
    assert bad["status"] == "OFFLINE_PREFLIGHT_BLOCKED"
    assert bad["checkbox"] == "OPEN"
