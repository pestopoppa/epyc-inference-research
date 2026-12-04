"""Unit tests for scripts/ds41_verify_p6_cpu_calib.py (DS41-VERIFY-0-LIVE-COST-CALIB-1, P6). No server launched."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "ds41_verify_p6_cpu_calib.py"
_spec = importlib.util.spec_from_file_location("ds41_p6", _P)
p6 = importlib.util.module_from_spec(_spec)
sys.modules["ds41_p6"] = p6
_spec.loader.exec_module(p6)


# ------------------------------------------------------------------ command construction
def test_cmd_pinning_and_port():
    cmd = p6.build_server_cmd(depth=2, ctx_tokens=1024)
    assert cmd[:2] == ["env", "HIP_VISIBLE_DEVICES=-1"]
    assert cmd[2:5] == ["numactl", "--cpunodebind=2,3", "--interleave=1,2,3"]
    assert cmd[5:8] == ["taskset", "-c", "48-95"]
    assert cmd[8] == str(p6.BINARY)
    assert cmd[cmd.index("--port") + 1] == "18412"
    assert cmd[cmd.index("-t") + 1] == "48"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "2"
    assert cmd[cmd.index("-md") + 1] == str(p6.DRAFT_MODEL)
    assert json.loads(cmd[cmd.index("--chat-template-kwargs") + 1]) == {"date_string": "2026-12-04"}


def test_true_nospec_has_no_draft():
    cmd = p6.build_server_cmd(depth=None, ctx_tokens=32768)
    assert "-md" not in cmd and "--spec-draft-n-max" not in cmd
    assert cmd[cmd.index("-m") + 1] == str(p6.TARGET_MODEL)


@pytest.mark.parametrize("port", [18399, 18500, 8080])
def test_port_band_rejected(port):
    with pytest.raises(ValueError):
        p6.build_server_cmd(port=port, depth=0, ctx_tokens=1024)


@pytest.mark.parametrize("port", [18400, 18499])
def test_port_band_edges_ok(port):
    p6.validate_cmd(p6.build_server_cmd(port=port, depth=0, ctx_tokens=1024), port)


@pytest.mark.parametrize("b", ["/mnt/raid0/llm/kernels/production/cpu/bin/llama-server",
                               "/mnt/raid0/llm/llama-worktrees/cpu-v11-foo/build/bin/llama-server"])
def test_immutable_v11_production_guard(b):
    with pytest.raises(ValueError):
        p6.build_server_cmd(depth=0, ctx_tokens=1024, binary=Path(b))


def test_request_pins_date():
    assert p6.build_request("hi")["chat_template_kwargs"] == {"date_string": "2026-12-04"}
    assert p6.build_request("hi", date="2027-01-01")["chat_template_kwargs"]["date_string"] == "2027-01-01"


def test_dry_run_schema(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert p6.main(["--dry-run", "--port", "18420", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    p6.validate_receipt(doc)
    assert doc["status"] == "DRY_RUN_OK" and doc["port"] == 18420
    assert set(doc["commands"]) == {"d1k", "d32k"}
    assert set(doc["commands"]["d1k"]) == {"nospec", "d0", "d1", "d2", "d3", "d4"}
    doc["port"] = 18421
    with pytest.raises(ValueError):
        p6.validate_receipt(doc)


def test_dry_run_rejects_bad_port():
    with pytest.raises(ValueError):
        p6.main(["--dry-run", "--port", "18500"])


# ------------------------------------------------------------------ CV gate / futility
def test_cv_gate():
    ok = p6.summarize([10.0, 10.1, 9.9, 10.05, 9.95])
    assert ok["cv_ok"] and ok["cv"] < 0.04 and ok["median"] == 10.0
    bad = p6.summarize([10.0, 12.0, 8.0, 11.0, 9.0])
    assert not bad["cv_ok"] and bad["cv"] > 0.04


def _sweep(spec_means, base=10.0):
    s = {}
    for ctx in ("d1k", "d32k"):
        s[ctx] = {"nospec": p6.summarize([base] * 5)}
        for d, m in zip(p6.DEPTHS, spec_means):
            s[ctx][f"d{d}"] = p6.summarize([m] * 5)
    return s


def test_futile_verdict():
    v = p6.futility_verdict(_sweep([9.0, 9.5, 9.7, 9.2, 8.8]))
    assert v["futile"] and v["verdict"] == "STOP_ON_FUTILITY" and v["cv_gate_passed"]


def test_non_futile_verdict():
    v = p6.futility_verdict(_sweep([9.0, 9.5, 11.0, 9.2, 8.8]))
    assert not v["futile"] and v["verdict"] == "CONTINUE"
    assert v["best"]["arm"] == "d2" and math.isclose(v["best"]["speedup"], 1.1)


def test_futility_inconclusive_when_cv_fails():
    s = _sweep([9.0] * 5)
    s["d1k"]["d3"] = p6.summarize([5.0, 9.0, 13.0])
    assert p6.futility_verdict(s)["verdict"] == "INCONCLUSIVE_CV_GATE"


def test_renewal_rate():
    assert p6.renewal_rate(100, 37) == 0.37 and p6.renewal_rate(0, 0) is None


# ------------------------------------------------------------------ DS41-CONF.1
def _rounds(n, seed=0, sharpen=1.0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        q = rng.random()
        y = int(rng.random() < q)
        z = math.log(max(q, 1e-9) / max(1 - q, 1e-9)) * sharpen
        out.append({"p": 1 / (1 + math.exp(-z)), "accepted": y})
    return out


def test_conf1_metrics_known_values():
    p, y = [0.9, 0.2, 0.6, 0.5], [1, 0, 0, 1]
    assert math.isclose(p6.brier(p, y), (0.01 + 0.04 + 0.36 + 0.25) / 4)
    ll = -(math.log(0.9) + math.log(0.8) + math.log(0.4) + math.log(0.5)) / 4
    assert math.isclose(p6.log_loss(p, y), ll)
    # cost 0.55: drafts rounds 0,2. utilities: r0 .45 (oracle .45), r1 0 (0), r2 -.55 (0), r3 0 (oracle .45)
    assert math.isclose(p6.regret(p, y, 0.55), (0.55 + 0.45) / 4)


def test_conf1_summary_ok_and_temperature():
    s = p6.conf1_summary(_rounds(800, sharpen=3.0))
    assert s["status"] == "OK" and s["n_rounds"] == 800
    assert s["temperature"] > 1.5  # overconfident inputs -> T > 1
    assert s["log_loss_scaled"] <= s["log_loss"] + 1e-9
    assert 0 <= s["brier"] <= 1 and 0 <= s["entropy"] <= math.log(2) and s["regret"] >= 0


def test_conf1_requires_500_uncensored():
    assert p6.conf1_summary(_rounds(499))["status"] == "INSUFFICIENT_ROUNDS"
    r = _rounds(600)
    r[3]["censored"] = True
    assert p6.conf1_summary(r)["status"] == "REJECTED_CENSORED_ROUNDS"


def test_sign_roundtrip():
    doc = p6.sign({"a": 1})
    assert doc["content_sha256"] == p6.canonical_sha(doc)


def test_dspark_engagement_and_missing_counters():
    cmd = p6.build_server_cmd(depth=1, ctx_tokens=1024)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert cmd[cmd.index("--spec-draft-p-min") + 1] == "0"
    with pytest.raises(ValueError, match="missing native"):
        p6.draft_counts({}, True)
    assert p6.draft_counts({"draft_n": 10, "draft_n_accepted": 0}, True) == (10, 0)
    with pytest.raises(ValueError):
        p6.draft_counts({"draft_n": 1, "draft_n_accepted": 2}, True)


def test_auc_ties_single_class_and_holdout():
    assert p6.roc_auc([0.1, 0.9], [0, 1]) == 1
    assert p6.roc_auc([0.5, 0.5], [0, 1]) == 0.5
    assert p6.roc_auc([0.1, 0.9], [1, 0]) == 0
    assert p6.roc_auc([0.1, 0.9], [0, 0]) is None
    rows = _rounds(600)
    result = p6.conf1_summary(rows)
    assert result["holdout"]["evaluation"] == [480, 600]
    assert sum(b["n"] for b in result["reliability_10bin"]) == 120
    changed = rows[:480] + [dict(r, accepted=not r["accepted"]) for r in rows[480:]]
    assert p6.conf1_summary(changed)["temperature"] == result["temperature"]


def test_full_context_warmup_and_fixed_workload(tmp_path, monkeypatch):
    from unittest.mock import Mock
    proc = Mock()
    monkeypatch.setattr(p6.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(p6, "_wait_health", Mock())
    post = Mock(return_value={"timings": {"predicted_per_second": 10, "draft_n": 100,
                                        "draft_n_accepted": 50}})
    monkeypatch.setattr(p6, "_post", post)
    result = p6.run_arm(p6.build_server_cmd(depth=1, ctx_tokens=32768), 18412, 32768,
                        5, p6.DEFAULT_DATE, tmp_path / "arm.log")
    assert post.call_count == 7
    bodies = [call.args[1] for call in post.call_args_list]
    assert all(body == bodies[0] for body in bodies)
    assert bodies[0]["max_tokens"] == 512 and bodies[0]["ignore_eos"]
    assert result["draft_n"] == 500 and result["cv_ok"]
    assert (tmp_path / "arm.responses.json").exists()
    proc.terminate.assert_called_once()


def test_live_summary_rejects_probability_proxy():
    assert p6.conf1_summary(_rounds(512), require_native=True)["status"] == "REJECTED_NON_NATIVE_CONFIDENCE"


def test_failed_cv_cannot_be_promoted_by_valid_confidence(tmp_path, monkeypatch):
    binary = tmp_path / "server"
    binary.touch()
    rounds_path = tmp_path / "native.jsonl"
    rounds_path.write_text("")
    monkeypatch.setattr(p6, "run_arm", lambda *a: p6.summarize([8, 12, 8, 12, 10]))
    out = tmp_path / "receipt.json"
    assert p6.main(["--binary", str(binary), "--conf-rounds", str(rounds_path), "--out", str(out)]) == 2
    doc = json.loads(out.read_text())
    assert doc["status"] == "INCONCLUSIVE_CV_GATE"
    p6.validate_receipt(doc)
