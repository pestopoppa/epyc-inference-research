"""Fail-closed teacher top-K logprob sidecar contract + DISTILL-TEACHER-TOS-GATE-1.

Pure-python validator (columns as dict of lists + declared dtypes). pyarrow is
optional: ``to_arrow_schema``/``write_parquet``/``read_parquet`` need it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

REQUIRED_DTYPES = {
    "trajectory_id": "string", "assistant_turn_index": "int32", "token_index": "int32",
    "token_id": "int32", "logprob": "float32", "topk_ids": "list<int32>",
    "topk_logprobs": "list<float32>", "segment": "string", "top_k_requested": "int32",
}
SEGMENT = "assistant_generated"
UNJUDGED_LABEL = "unjudged-distillation-v1"
RENORM_TOL = 1e-6


class ContractError(ValueError):
    """Sidecar contract violation (fail closed)."""


@dataclass
class Sidecar:
    columns: dict[str, list]
    dtypes: dict[str, str]
    meta: dict[str, Any] = field(default_factory=dict)  # vocab_size, spans, provenance


def _fail(msg: str):
    raise ContractError(msg)


def validate_sidecar(sc: Sidecar) -> None:
    for c, dt in REQUIRED_DTYPES.items():
        if c not in sc.columns:
            _fail(f"missing column {c}")
        if sc.dtypes.get(c) != dt:
            _fail(f"column {c} dtype {sc.dtypes.get(c)!r} != required {dt!r}")
    n = len(sc.columns["token_id"])
    if n == 0 or any(len(sc.columns[c]) != n for c in REQUIRED_DTYPES):
        _fail("empty or ragged columns")
    vocab = sc.meta.get("vocab_size")
    if not isinstance(vocab, int) or vocab <= 0:
        _fail("meta.vocab_size missing/invalid")
    _validate_provenance(sc.meta.get("provenance"))
    spans = sc.meta.get("spans")
    if not isinstance(spans, dict) or not spans:
        _fail("explicit assistant_generated spans missing")
    ntok: dict[str, int] = {}
    cols = sc.columns
    for i in range(n):
        t = cols["trajectory_id"][i]
        ntok[t] = max(ntok.get(t, 0), cols["token_index"][i] + 1)
        if cols["segment"][i] != SEGMENT:
            _fail(f"row {i}: segment {cols['segment'][i]!r} != {SEGMENT}")
        k = cols["top_k_requested"][i]
        ids, lps = cols["topk_ids"][i], cols["topk_logprobs"][i]
        if not (isinstance(k, int) and 0 < k <= vocab):
            _fail(f"row {i}: bad top_k_requested {k!r}")
        if len(ids) != k or len(lps) != k:
            _fail(f"row {i}: short/long K: len={len(ids)}/{len(lps)} != top_k_requested={k}")
        if any(not isinstance(x, int) or not 0 <= x < vocab for x in [cols["token_id"][i], *ids]):
            _fail(f"row {i}: token id not an in-vocab int")
        if any(not isinstance(x, (int, float)) or math.isnan(x) or x > 1e-6 for x in lps):
            _fail(f"row {i}: invalid logprob")
        mass = sum(math.exp(x) for x in lps)
        if mass > 1 + 1e-4:
            _fail(f"row {i}: probability mass {mass:.6f} > 1")
        if k < vocab and abs(mass - 1.0) < RENORM_TOL:
            _fail(f"row {i}: renormalized top-K (mass={mass:.9f} with K={k} < vocab)")
    for t, cnt in ntok.items():
        sp = spans.get(t)
        if not sp:
            _fail(f"trajectory {t}: no assistant_generated span")
        last_end = 0
        for s in sp:
            if not (isinstance(s, (list, tuple)) and len(s) == 2 and all(isinstance(x, int) for x in s)):
                _fail(f"trajectory {t}: malformed span {s!r}")
            a, b = s
            if not (0 <= a < b <= cnt) or a < last_end:
                _fail(f"trajectory {t}: invalid/out-of-bounds/overlapping span {s!r} (n_tokens={cnt})")
            last_end = b
    for t in spans:
        if t not in ntok:
            _fail(f"span for unknown trajectory {t}")


def _validate_provenance(p: Any) -> None:
    if not isinstance(p, dict):
        _fail("provenance missing")
    j = p.get("judge")
    if not isinstance(j, dict) or "bypassed" not in j or not isinstance(j["bypassed"], bool):
        _fail("provenance.judge.bypassed missing/non-bool")
    if j["bypassed"] and p.get("label") != UNJUDGED_LABEL:
        _fail(f"judge.bypassed requires label {UNJUDGED_LABEL}")
    if not j["bypassed"] and p.get("label") == UNJUDGED_LABEL:
        _fail("judged data must not carry unjudged label")
    if "label" not in p:
        _fail("provenance.label missing")


def to_arrow_schema():
    import pyarrow as pa
    m = {"string": pa.string(), "int32": pa.int32(), "float32": pa.float32(),
         "list<int32>": pa.list_(pa.int32()), "list<float32>": pa.list_(pa.float32())}
    return pa.schema([(c, m[d]) for c, d in REQUIRED_DTYPES.items()])


def write_parquet(sc: Sidecar, path: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    validate_sidecar(sc)
    t = pa.table(sc.columns, schema=to_arrow_schema())
    t = t.replace_schema_metadata({b"sidecar_meta": json.dumps(sc.meta).encode()})
    pq.write_table(t, path)


def read_parquet(path: str) -> Sidecar:
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    dt = {f.name: str(f.type) for f in t.schema}
    sc = Sidecar(t.to_pydict(), dt, json.loads((t.schema.metadata or {}).get(b"sidecar_meta", b"{}")))
    validate_sidecar(sc)
    return sc


# ---------------- DISTILL-TEACHER-TOS-GATE-1 ----------------

SELF_HOSTED_PORTS = {8070, 8074, 8083, 8102}
BLOCKED_KINDS = {"codex", "claude-code", "claude_code", "commercial-api", "subscription-cli"}
BLOCKED_HOSTS = ("openai.com", "anthropic.com", "googleapis.com", "google.com", "chatgpt.com", "claude.ai")
BLOCKED_NAMES = re.compile(r"\b(codex|claude|gpt-?\d|chatgpt|gemini|o[134]-)", re.I)
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class TosGateError(PermissionError):
    pass


def sign_clearance(rec: dict, key: bytes) -> str:
    body = json.dumps({k: v for k, v in rec.items() if k != "signature"}, sort_keys=True).encode()
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def verify_clearance(rec: Any, teacher_id: str, key: bytes, now: datetime | None = None) -> None:
    if not isinstance(rec, dict):
        raise TosGateError("clearance malformed")
    for f in ("operator", "teacher_id", "scope", "expires_at", "signature"):
        if not rec.get(f) or not isinstance(rec[f], str):
            raise TosGateError(f"clearance missing {f}")
    if not key or not hmac.compare_digest(rec["signature"], sign_clearance(rec, key)):
        raise TosGateError("clearance signature invalid")
    if rec["teacher_id"] != teacher_id:
        raise TosGateError("clearance teacher_id mismatch")
    if rec["scope"] != "distillation":
        raise TosGateError("clearance scope must be 'distillation'")
    try:
        exp = datetime.fromisoformat(rec["expires_at"])
    except ValueError:
        raise TosGateError("clearance expires_at unparsable") from None
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if exp <= (now or datetime.now(timezone.utc)):
        raise TosGateError("clearance expired")


def _is_self_hosted(src: dict) -> bool:
    if src.get("kind") in BLOCKED_KINDS or src.get("proxied"):
        return False
    if src.get("open_weight") is not True:
        return False
    if src.get("local_weights"):
        return True
    m = re.fullmatch(r"https?://([^/:]+):(\d+)(/.*)?", str(src.get("endpoint", "")))
    return bool(m and m[1] in LOCAL_HOSTS and int(m[2]) in SELF_HOSTED_PORTS)


def gate_teacher_source(src: dict, clearance: Any = None, key: bytes = b"",
                        now: datetime | None = None) -> str:
    """Return 'self_hosted' or 'cleared'; raise TosGateError otherwise."""
    if not isinstance(src, dict):
        raise TosGateError("teacher source malformed")
    if _is_self_hosted(src):
        name = str(src.get("model", ""))
        if not BLOCKED_NAMES.search(name):
            return "self_hosted"
    tid = str(src.get("teacher_id") or src.get("model") or "")
    if clearance is None:
        raise TosGateError(f"teacher {tid!r} blocked: not a self-hosted open-weight teacher; no ToS clearance")
    verify_clearance(clearance, tid, key, now)
    return "cleared"


def gate_export_license(src: dict, license_id: str) -> None:
    """Commercial subscription trajectories may never be exported as CC BY 4.0."""
    commercial = (src.get("kind") in BLOCKED_KINDS or src.get("proxied")
                  or any(h in str(src.get("endpoint", "")) for h in BLOCKED_HOSTS)
                  or not _is_self_hosted(src))
    if commercial and re.sub(r"[\s_]", "-", license_id).lower().startswith("cc-by"):
        raise TosGateError("commercial-teacher trajectories must not be exported under CC BY 4.0")
