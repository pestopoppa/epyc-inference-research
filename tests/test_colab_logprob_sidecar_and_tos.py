import copy
import math
from datetime import datetime, timedelta, timezone

import pytest

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.colab_prep import logprob_sidecar_and_tos as m

V = 1000


def _row_lp(k=3):
    ps = [0.4, 0.2, 0.1, 0.05][:k]
    return [math.log(p) for p in ps]


def good(k=3, n=4):
    cols = {c: [] for c in m.REQUIRED_DTYPES}
    for i in range(n):
        cols["trajectory_id"].append("t1")
        cols["assistant_turn_index"].append(1)
        cols["token_index"].append(i)
        cols["token_id"].append(5 + i)
        cols["logprob"].append(-0.9)
        cols["topk_ids"].append(list(range(k)))
        cols["topk_logprobs"].append(_row_lp(k))
        cols["segment"].append(m.SEGMENT)
        cols["top_k_requested"].append(k)
    meta = {"vocab_size": V, "spans": {"t1": [[0, n]]},
            "provenance": {"judge": {"bypassed": True}, "label": m.UNJUDGED_LABEL}}
    return m.Sidecar(cols, dict(m.REQUIRED_DTYPES), meta)


def bad(mut):
    sc = good()
    mut(sc)
    with pytest.raises(m.ContractError):
        m.validate_sidecar(sc)


def test_good_passes():
    m.validate_sidecar(good())


@pytest.mark.parametrize("col,dt", [("token_id", "int64"), ("token_id", "uint32"),
                                    ("token_id", "float32"), ("topk_ids", "list<int64>"),
                                    ("logprob", "float64")])
def test_dtype_drift(col, dt):
    bad(lambda s: s.dtypes.__setitem__(col, dt))


def test_missing_column():
    bad(lambda s: s.columns.pop("segment"))


def test_bad_segment():
    bad(lambda s: s.columns["segment"].__setitem__(0, "user"))


def test_renormalized():
    def mut(s):
        for i in range(4):
            lp = s.columns["topk_logprobs"][i]
            z = math.log(sum(math.exp(x) for x in lp))
            s.columns["topk_logprobs"][i] = [x - z for x in lp]
    bad(mut)


def test_mass_over_one():
    bad(lambda s: s.columns["topk_logprobs"].__setitem__(0, [-0.1, -0.1, -0.1]))


def test_short_k():
    bad(lambda s: s.columns["topk_ids"].__setitem__(1, [0, 1]))


def test_short_k_logprobs_only():
    bad(lambda s: s.columns["topk_logprobs"].__setitem__(1, _row_lp(3)[:2]))


def test_full_vocab_normalized_ok():
    sc = good(k=2)
    sc.meta["vocab_size"] = 2
    sc.columns["topk_logprobs"] = [[math.log(0.7), math.log(0.3)]] * 4
    sc.columns["token_id"] = [0, 1, 0, 1]
    m.validate_sidecar(sc)


@pytest.mark.parametrize("spans", [None, {}, {"t1": []}, {"t1": [[0, 99]]}, {"t1": [[2, 2]]},
                                   {"t1": [[-1, 2]]}, {"t1": [[0, 3], [2, 4]]}, {"t1": [["a", 2]]},
                                   {"t2": [[0, 4]]}, {"t1": [[0, 4]], "t9": [[0, 1]]}])
def test_bad_spans(spans):
    def mut(s):
        if spans is None:
            s.meta.pop("spans")
        else:
            s.meta["spans"] = copy.deepcopy(spans)
    bad(mut)


@pytest.mark.parametrize("prov", [None, {}, {"label": m.UNJUDGED_LABEL},
                                  {"judge": {"bypassed": True}},
                                  {"judge": {"bypassed": True}, "label": "x"},
                                  {"judge": {"bypassed": "yes"}, "label": m.UNJUDGED_LABEL},
                                  {"judge": {"bypassed": False}, "label": m.UNJUDGED_LABEL}])
def test_provenance(prov):
    def mut(s):
        if prov is None:
            s.meta.pop("provenance")
        else:
            s.meta["provenance"] = prov
    bad(mut)


def test_judged_ok():
    sc = good()
    sc.meta["provenance"] = {"judge": {"bypassed": False}, "label": "independent-review"}
    m.validate_sidecar(sc)


def test_parquet_roundtrip():
    pytest.importorskip("pyarrow")
    import tempfile
    p = tempfile.mkdtemp() + "/s.parquet"
    m.write_parquet(good(), p)
    assert m.read_parquet(p).columns["token_id"] == [5, 6, 7, 8]


# ---- ToS gate ----
KEY = b"operator-key"
NOW = datetime(2026, 12, 22, tzinfo=timezone.utc)


def src(**kw):
    d = {"kind": "llama-server", "endpoint": "http://localhost:8070/v1", "model": "qwen4",
         "open_weight": True}
    d.update(kw)
    return d


def clearance(**kw):
    r = {"operator": "op", "teacher_id": "codex-x", "scope": "distillation",
         "expires_at": (NOW + timedelta(days=30)).isoformat()}
    r.update(kw)
    r.setdefault("signature", m.sign_clearance(r, KEY))
    return r


@pytest.mark.parametrize("port", [8070, 8074, 8083, 8102])
def test_self_hosted_allowed(port):
    assert m.gate_teacher_source(src(endpoint=f"http://127.0.0.1:{port}/v1")) == "self_hosted"


def test_local_weights_allowed():
    assert m.gate_teacher_source({"kind": "local", "open_weight": True, "local_weights": "/m/q.gguf",
                                  "model": "qwen4"}) == "self_hosted"


@pytest.mark.parametrize("s", [
    {"kind": "codex", "teacher_id": "codex-x", "model": "codex"},
    {"kind": "claude-code", "teacher_id": "codex-x", "model": "claude-sonnet"},
    {"kind": "commercial-api", "endpoint": "https://api.openai.com/v1", "teacher_id": "codex-x"},
    {"kind": "commercial-api", "endpoint": "https://api.anthropic.com", "teacher_id": "codex-x"},
    {"kind": "commercial-api", "endpoint": "https://generativelanguage.googleapis.com",
     "teacher_id": "codex-x"},
    src(proxied=True, teacher_id="codex-x"),
    src(endpoint="http://localhost:9999", teacher_id="codex-x"),
    src(endpoint="http://evil.com:8070", teacher_id="codex-x"),
    src(open_weight=False, teacher_id="codex-x"),
    src(model="gpt-4o", teacher_id="codex-x"),
])
def test_blocked(s):
    with pytest.raises(m.TosGateError):
        m.gate_teacher_source(s)


def test_signed_clearance_accepted():
    s = {"kind": "codex", "teacher_id": "codex-x"}
    assert m.gate_teacher_source(s, clearance(), KEY, NOW) == "cleared"


@pytest.mark.parametrize("c,key", [
    ("junk", KEY), ({}, KEY),
    ({**clearance(), "signature": "00"}, KEY),
    ({k: v for k, v in clearance().items() if k != "signature"}, KEY),
    (clearance(), b"wrong"), (clearance(), b""),
    (clearance(teacher_id="other"), KEY),
    (clearance(scope="eval"), KEY),
    (clearance(expires_at=(NOW - timedelta(days=1)).isoformat()), KEY),
    (clearance(expires_at="not-a-date"), KEY),
    (clearance(operator=""), KEY),
])
def test_bad_clearance(c, key):
    with pytest.raises(m.TosGateError):
        m.gate_teacher_source({"kind": "codex", "teacher_id": "codex-x"}, c, key, NOW)


def test_tampered_clearance():
    c = clearance()
    c["operator"] = "mallory"
    with pytest.raises(m.TosGateError):
        m.gate_teacher_source({"kind": "codex", "teacher_id": "codex-x"}, c, KEY, NOW)


@pytest.mark.parametrize("lic", ["CC-BY-4.0", "cc by 4.0", "CC_BY_4.0"])
def test_no_ccby_for_commercial(lic):
    with pytest.raises(m.TosGateError):
        m.gate_export_license({"kind": "codex"}, lic)


def test_ccby_ok_for_self_hosted_and_other_license_ok():
    m.gate_export_license(src(), "CC-BY-4.0")
    m.gate_export_license({"kind": "codex"}, "proprietary-internal")
