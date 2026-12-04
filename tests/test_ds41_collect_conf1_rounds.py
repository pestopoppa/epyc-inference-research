"""Unit tests for scripts/ds41_collect_conf1_rounds.py (DS41-CONF.1 collector). No server, no network."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "ds41_collect_conf1_rounds.py"
_spec = importlib.util.spec_from_file_location("ds41_conf1_collect", _P)
c1 = importlib.util.module_from_spec(_spec)
sys.modules["ds41_conf1_collect"] = c1
_spec.loader.exec_module(c1)
p6 = c1.p6


def test_ports_band_and_distinct():
    assert c1.check_ports(18413, 18412) == (18413, 18412)
    with pytest.raises(ValueError):
        c1.check_ports(8080, 18412)
    with pytest.raises(ValueError):
        c1.check_ports(18412, 18500)
    with pytest.raises(ValueError):
        c1.check_ports(18412, 18412)


def test_requests_pin_date_and_greedy():
    t = c1.template_request("hi", "2026-12-04")
    assert t["chat_template_kwargs"] == {"date_string": "2026-12-04"}
    r = c1.next_token_request("abc", 7)
    assert r["n_predict"] == 1 and r["temperature"] == 0.0 and r["n_probs"] == 7 and r["post_sampling_probs"] is False


@pytest.mark.parametrize("resp", [
    {"completion_probabilities": [{"token": "a", "logprob": math.log(0.6),
                                   "top_logprobs": [{"token": "a", "logprob": math.log(0.6)},
                                                    {"token": "b", "logprob": math.log(0.3)}]}]},
    {"completion_probabilities": [{"token": "a", "prob": 0.6,
                                   "top_probs": [{"token": "a", "prob": 0.6}, {"token": "b", "prob": 0.3}]}]},
    {"completion_probabilities": [{"content": "a", "probs": [{"tok_str": "a", "prob": 0.6},
                                                             {"tok_str": "b", "prob": 0.3}]}]},
])
def test_parse_formats(resp):
    tok, top = c1.parse_next_token(resp)
    assert tok == "a" and top[0][0] == "a" and top[0][1] == pytest.approx(0.6) and top[1][1] == pytest.approx(0.3)


def test_parse_no_probs():
    assert c1.parse_next_token({"content": "x"}) == ("x", [])


def test_entropy_topk_residual():
    h, mass = c1.entropy_topk([("a", 0.5), ("b", 0.25)])
    exp = -(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))
    assert h == pytest.approx(exp) and mass == pytest.approx(0.75)
    assert c1.entropy_topk([]) == (None, 0.0)


def test_make_row_accept_reject_and_censor():
    top = [("a", 0.7), ("b", 0.2)]
    r = c1.make_row(0, 0, 0, "a", top, "a", [("a", 0.9)], "2026-12-04")
    assert r["accepted"] is True and r["p"] == pytest.approx(0.7) and r["censored"] is False
    assert r["logit_p"] == pytest.approx(math.log(0.7 / 0.3)) and r["target_p"] == pytest.approx(0.9)
    assert set(c1.ROW_KEYS) <= set(r)
    r = c1.make_row(1, 0, 1, "a", top, "b", [], "2026-12-04")
    assert r["accepted"] is False and r["censored"] is False
    r = c1.make_row(2, 0, 2, "a", [], "a", [], "2026-12-04")  # no probs -> no p -> censored
    assert r["censored"] is True and r["p"] is None
    r = c1.make_row(3, 0, 3, "a", top, None, [], "2026-12-04")  # no target label -> censored
    assert r["censored"] is True and r["accepted"] is None


def test_validate_rows_statuses():
    good = [c1.make_row(i, 0, i, "a", [("a", 0.6)], "a" if i % 2 else "b", [], "d") for i in range(10)]
    assert c1.validate_rows(good, min_rounds=10)["status"] == "OK"
    assert c1.validate_rows(good, min_rounds=11)["status"] == "INSUFFICIENT_ROUNDS"
    cens = good + [c1.make_row(10, 0, 10, "a", [], "a", [], "d")]
    v = c1.validate_rows(cens, min_rounds=10)
    assert v["status"] == "CENSORED_ROWS" and v["n_censored"] == 1
    assert c1.validate_rows(good + [dict(good[0])], min_rounds=10)["status"] == "DUPLICATE_ROUNDS"
    bad = [dict(good[0], schema="x")] + good[1:]
    assert c1.validate_rows(bad, min_rounds=10)["status"] == "BAD_SCHEMA"


def test_collect_synthetic_500_uncensored_and_p6_compatible(tmp_path):
    rows = c1.collect(c1.synthetic_fetch_factory(), 520, "2026-12-04", per_prompt=40)
    assert len(rows) == 520 and [r["round"] for r in rows] == list(range(520))
    v = c1.validate_rows(rows)
    assert v["status"] == "OK" and v["n_censored"] == 0
    assert all(0 <= r["p"] <= 1 for r in rows) and {r["accepted"] for r in rows} == {True, False}
    out = tmp_path / "r.jsonl"
    c1.write_jsonl(rows, out)
    s = p6.conf1_summary(p6.load_rounds(out))
    assert s["status"] == "OK" and s["n_rounds"] == 520 and s["temperature"] > 0


def test_collect_advances_along_target_and_uses_date():
    seen = []

    def fetch(role, path, body):
        seen.append((role, path, body))
        if path == "/apply-template":
            return {"prompt": "P:" + body["chat_template_kwargs"]["date_string"]}
        tok = "x" if role == "target" else "y"
        return {"completion_probabilities": [{"token": tok, "logprob": math.log(0.5),
                                              "top_logprobs": [{"token": tok, "logprob": math.log(0.5)}]}]}

    rows = c1.collect(fetch, 3, "2030-01-01", per_prompt=5)
    prefixes = [b["prompt"] for r, p, b in seen if r == "target" and p == "/completion"]
    assert prefixes == ["P:2030-01-01", "P:2030-01-01x", "P:2030-01-01xx"]
    assert all(r["accepted"] is False and not r["censored"] for r in rows)


def test_main_dry_run_no_write_by_default(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(c1, "DEFAULT_OUT", tmp_path / "should_not_exist.jsonl")
    assert c1.main(["--dry-run"]) == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert doc["dry_run"] is True and doc["validation"]["status"] == "OK" and doc["conf1"]["status"] == "OK"
    assert "out" not in doc and not (tmp_path / "should_not_exist.jsonl").exists()


def test_main_dry_run_with_out_writes_and_p6_reads(capsys, tmp_path):
    out = tmp_path / "c.jsonl"
    assert c1.main(["--dry-run", "--rounds", "600", "--out", str(out)]) == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert doc["out"] == str(out) and len(doc["jsonl_sha256"]) == 64
    assert p6.conf1_summary(p6.load_rounds(out))["n_rounds"] == 600


def test_main_rejects_low_rounds_and_bad_port():
    with pytest.raises(SystemExit):
        c1.main(["--dry-run", "--rounds", "499"])
    with pytest.raises(ValueError):
        c1.main(["--dry-run", "--draft-port", "8080"])


def test_native_round_parser_rejects_censored_tails_and_duplicates():
    record = {"round": 0, "slot": 0, "n_past": 10, "block": 1,
              "conf": [0.8], "accepted": [1], "evaluated": [1], "n_accepted": 1}
    rows = c1.native_rows([record], "2026-12-04")
    assert rows[0]["p"] == 0.8 and rows[0]["accepted"]
    assert rows[0]["confidence_source"] == "dspark_confidence_head"
    with pytest.raises(ValueError, match="depth-one"):
        c1.native_rows([dict(record, evaluated=[0])], "d")
    with pytest.raises(ValueError, match="duplicate"):
        c1.native_rows([record, record], "d")
    with pytest.raises(ValueError, match="confidence"):
        c1.native_rows([dict(record, conf=[float("nan")])], "d")


def test_live_proxy_collection_disabled():
    with pytest.raises(SystemExit):
        c1.main([])
