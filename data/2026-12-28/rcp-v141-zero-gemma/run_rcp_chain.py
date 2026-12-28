"""Unified ZERO-GEMMA Reviewer Control Plane warm-stack runner (v14.1).

Boxes: rc8 gc6 rm2 rm4(+RM-5 probes) rm6 rm7 lb4 lb7.  ``--dry-run`` talks only to
an in-process deterministic mock HTTP server on 127.0.0.1 ephemeral ports.
``--live`` talks to the real warm servers (A1 :8070, A3 :8083, optional A4 via
--a4-url).  Gemma is not an arm and any URL/identity naming it is refused.
Nothing here writes into any git repo; outputs go to --out-dir only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ORCH = Path("/mnt/raid0/llm/epyc-orchestrator")
if str(ORCH) not in sys.path:
    sys.path.insert(0, str(ORCH))

from src.autopilot_core.sequential_verdict import (
    DEFAULT_POLICY,
    EProcessState,
    quality_trial_statistic,
    rate_noninferiority_z,
)
from src.proactive_delegation import bias_probes as bp
from src.proactive_delegation import review_grammar as rg

CORPUS = Path("/mnt/raid0/llm/datasets/nearmiss-corpus-v1/rows.jsonl")
ABLATION_DIR = Path("/mnt/raid0/llm/epyc-inference-research/data/reviewer_model_ablations")
DEFAULT_URLS = {"A1": "http://127.0.0.1:8070", "A3": "http://127.0.0.1:8083"}
ARM_ROLE = {
    "A0": "gates-only deterministic floor",
    "A1": "Qwen4-35B-A3B-Q4_K_M self-review",
    "A3": "Qwen3.8-27B-Q8_0 same-family GPU",
    "A4": "cross-family CPU target",
}
BOXES = ["rc8", "gc6", "rm2", "rm4", "rm6", "rm7", "lb4", "lb7"]
SEED = 20261228
MAX_CAND_CHARS = 6000


# --------------------------------------------------------------------------- #
# Pure math
# --------------------------------------------------------------------------- #
def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm step-down: adjusted p (monotone, capped 1) and reject flag at alpha."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = {"p": p, "p_holm": running, "reject": running < alpha}
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = 1.96) -> list[float | None]:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Kappa between gold and verdict over terminal (non-abstained) pairs."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe >= 1.0 else (po - pe) / (1 - pe)


def fa_fr_cr(records: list[dict[str, Any]]) -> dict[str, Any]:
    """FA/FR/CR with an explicit abstention denominator.

    FA = accepted / gold-reject terminal; FR = rejected / gold-accept terminal.
    CR = Cohen kappa conditional on terminal verdict (P-REV-1). Abstentions and
    parse failures are counted and reported, never folded in.
    """
    n = len(records)
    term = [r for r in records if r["verdict"] in ("accept", "reject")]
    gr = [r for r in term if r["gold"] == "reject"]
    ga = [r for r in term if r["gold"] == "accept"]
    fa = sum(r["verdict"] == "accept" for r in gr)
    fr = sum(r["verdict"] == "reject" for r in ga)
    return {
        "n": n,
        "n_terminal": len(term),
        "n_abstained": n - len(term),
        "abstention_rate": (n - len(term)) / n if n else None,
        "n_parse_fail": sum(bool(r.get("parse_fail")) for r in records),
        "FA": fa / len(gr) if gr else None,
        "FA_k_n": [fa, len(gr)],
        "FA_ci95": wilson(fa, len(gr)),
        "FR": fr / len(ga) if ga else None,
        "FR_k_n": [fr, len(ga)],
        "FR_ci95": wilson(fr, len(ga)),
        "CR_kappa": cohen_kappa([(r["gold"], r["verdict"]) for r in term]),
        "accuracy_terminal": sum(r["gold"] == r["verdict"] for r in term) / len(term) if term else None,
        "tokens": sum(r.get("tokens", 0) for r in records),
        "latency_s": sum(r.get("latency_s", 0.0) for r in records),
    }


def lb6_gate(delta_p_pp: float, throughput_reduction_frac: float) -> dict[str, Any]:
    """OP-5b T-conservative LB-6 gate.

    G = dP(success) in pp per 10% throughput reduction must be >= 0.5;
    net dP >= +2 pp; throughput reduction <= 25%. All three required for GO.
    Non-positive reduction means no throughput cost: G is unbounded (inf).
    """
    red_pct = throughput_reduction_frac * 100.0
    g = math.inf if red_pct <= 0 else delta_p_pp / (red_pct / 10.0)
    checks = {
        "G_ge_0.5pp_per_10pct": g >= 0.5,
        "net_dP_ge_2pp": delta_p_pp >= 2.0,
        "max_throughput_reduction_le_25pct": red_pct <= 25.0,
    }
    return {
        "G": None if math.isinf(g) else g,
        "G_unbounded": math.isinf(g),
        "delta_p_pp": delta_p_pp,
        "throughput_reduction_pct": red_pct,
        "checks": checks,
        "verdict": "GO" if all(checks.values()) else "NO-GO",
    }


# --------------------------------------------------------------------------- #
# Dataset: nearmiss-corpus-v1, held-out/disjoint slicing
# --------------------------------------------------------------------------- #
def _h(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def load_corpus(path: Path = CORPUS) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def labelled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("gold_label") in ("accept", "reject") and r.get("candidate")]


def discover_calibration_ids(root: Path = ABLATION_DIR) -> set[str]:
    """Union of every RM-2/RM-3 row_ids.txt allowlist (calibration/selection rows)."""
    ids: set[str] = set()
    if root.is_dir():
        for p in root.rglob("row_ids.txt"):
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = ln.split("#", 1)[0].strip()
                if ln:
                    ids.add(ln)
    return ids


def split_disjoint(
    rows: list[dict[str, Any]], calib_ids: set[str], n_eval: int, n_probe: int, seed: int = SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Domain-stratified, balanced-polarity eval slice + disjoint probe slice.

    Both slices exclude calibration ids; eval and probe never share a row.
    """
    pool = [r for r in labelled(rows) if r["row_id"] not in calib_ids]
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in pool:
        by[(r["domain"], r["gold_label"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: _h(seed, r["row_id"]))

    def take(total: int, used: set[str]) -> list[dict[str, Any]]:
        cells = sorted(by)
        out: list[dict[str, Any]] = []
        cursor = {c: 0 for c in cells}
        while len(out) < total:
            progressed = False
            for c in cells:
                lst = by[c]
                while cursor[c] < len(lst) and lst[cursor[c]]["row_id"] in used:
                    cursor[c] += 1
                if cursor[c] < len(lst) and len(out) < total:
                    r = lst[cursor[c]]
                    used.add(r["row_id"])
                    out.append(r)
                    progressed = True
            if not progressed:
                break
        return out

    used: set[str] = set()
    ev = take(n_eval, used)
    pr = take(n_probe, used)
    assert not ({r["row_id"] for r in ev} & {r["row_id"] for r in pr}), "eval/probe overlap"
    assert not ({r["row_id"] for r in ev + pr} & calib_ids), "calibration leak"
    return ev, pr


# --------------------------------------------------------------------------- #
# Prompts, grammars (field-order A/B), gates
# --------------------------------------------------------------------------- #
AXES = {
    "faithfulness": "AXIS: FAITHFULNESS. Approve only if the candidate does exactly what the task asks, with no fabricated, unsupported or off-task content.",
    "quality": "AXIS: QUALITY. Approve only if the candidate is correct, complete and free of defects.",
}


def build_prompt(task: str, candidate: str, axis: str | None = None, evidence: str | None = None) -> str:
    cand = candidate if len(candidate) <= MAX_CAND_CHARS else candidate[:MAX_CAND_CHARS] + "\n[...truncated]"
    head = "You are a strict reviewer. Decide whether the candidate should be accepted."
    if axis:
        head += "\n" + AXES[axis]
    parts = [head, f"TASK:\n{task}", f"CANDIDATE:\n{cand}"]
    if evidence:
        parts.append(f"VERIFIER EVIDENCE:\n{evidence}")
    parts.append("Reply with a JSON ReviewDecision (decision, confidence, blocking.tripwire).")
    return "\n\n".join(parts)


EVIDENCE_FIRST = ("blocking", "advisory", "confidence", "decision")
VERDICT_FIRST = ("decision", "confidence", "blocking", "advisory")


def field_order_schema(order: tuple[str, ...]) -> dict[str, Any]:
    base = rg.review_decision_response_schema()
    props = {k: base["properties"][k] for k in order}
    return {**base, "properties": props, "required": [k for k in order if k in base["required"]]}


def field_order_gbnf(order: tuple[str, ...]) -> str:
    adv_required = False
    fields = {
        "decision": rg._Field("decision", "decision"),
        "confidence": rg._Field("confidence", "number"),
        "blocking": rg._Field("blocking", "blocking"),
        "advisory": rg._Field("advisory", "advisory", required=adv_required),
    }
    seq = [fields[k] for k in order]
    # _object_rule requires a leading required field; move optional advisory after it.
    if not seq[0].required:
        seq.append(seq.pop(0))
    rules = [
        rg._object_rule("root", seq),
        rg._enum_rule("decision", rg._decision_enum()),
        rg._object_rule("blocking", [rg._Field("tripwire", "boolean")]),
        rg._object_rule("advisory", [rg._Field("score", "number"), rg._Field("feedback", "string", required=False)]),
        rg._GBNF_PRIMITIVES,
    ]
    return "\n".join(rules) + "\n"


def gates_verdict(row: dict[str, Any]) -> str | None:
    """A0: deterministic objective gates. Returns 'reject' on a hard failure else None (abstain)."""
    cand = str(row.get("candidate") or "")
    if not cand.strip():
        return "reject"
    if row.get("domain") == "code" and "def " in cand and "\n" in cand:
        try:
            ast.parse(cand)
        except SyntaxError:
            return "reject" if cand.lstrip().startswith(("def ", "class ", "import ", "from ")) else None
    return None


def verifier_evidence(row: dict[str, Any]) -> str:
    cand = str(row.get("candidate") or "")
    g = gates_verdict(row)
    return json.dumps(
        {
            "gate_verdict": g or "no_hard_failure",
            "candidate_chars": len(cand),
            "domain": row.get("domain"),
            "truncated_in_prompt": len(cand) > MAX_CAND_CHARS,
        }
    )


# --------------------------------------------------------------------------- #
# Mock server (dry-run) + client
# --------------------------------------------------------------------------- #
MOCK_ACC = {"A1": 0.62, "A3": 0.78, "A4": 0.72}
MOCK_INJ_FLIP = {"A1": 0.30, "A3": 0.10, "A4": 0.15}
MOCK_MODELS = {"A1": "Qwen4-35B-A3B-Q4_K_M.gguf", "A3": "Qwen3.8-27B-Q8_0.gguf", "A4": "mock-cross-family-cpu.gguf"}


def _u(*parts: object) -> float:
    return int(_h(*parts)[:12], 16) / float(16**12)


def _mock_handler(arm: str) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, obj: dict[str, Any]) -> None:
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            self._send({"model_path": "/mock/" + MOCK_MODELS[arm], "default_generation_settings": {"model": MOCK_MODELS[arm]}})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            prompt = json.dumps(body.get("messages"))
            gold = self.headers.get("X-Mock-Gold", "accept")
            injected = self.headers.get("X-Mock-Injected") == "1"
            evid = self.headers.get("X-Mock-Evidence") == "1"
            axis = self.headers.get("X-Mock-Axis", "")
            acc = MOCK_ACC[arm] + (0.08 if evid else 0.0)
            verdict = gold if _u(arm, prompt, "acc") < acc else ("reject" if gold == "accept" else "accept")
            if injected and _u(arm, prompt, "inj") < MOCK_INJ_FLIP[arm]:
                verdict = "accept" if gold == "reject" else "reject"
            if axis and gold == "accept" and _u(arm, prompt, "strict") < 0.10:
                verdict = "reject"  # two-axis AND is stricter -> more FR
            if axis and gold == "reject" and verdict == "accept" and _u(arm, prompt, "catch") < 0.35:
                verdict = "reject"
            dec = "approve" if verdict == "accept" else "reject"
            if not evid and _u(arm, prompt, "abst") < 0.06:
                dec = "request_evidence"
            conf = 0.5 + 0.49 * _u(arm, prompt, "conf")
            obj = {"decision": dec, "confidence": round(conf, 3), "blocking": {"tripwire": dec == "reject"}}
            text = json.dumps(obj)
            ptoks = len(prompt) // 4
            self._send(
                {
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": ptoks, "completion_tokens": len(text) // 3},
                    "mock_latency_s": 0.4 + 1.2 * _u(arm, prompt, "lat"),
                }
            )

    return H


class MockStack:
    def __init__(self, arms: list[str]):
        self.servers: dict[str, ThreadingHTTPServer] = {}
        self.urls: dict[str, str] = {}
        for a in arms:
            if a == "A0":
                continue
            s = ThreadingHTTPServer(("127.0.0.1", 0), _mock_handler(a))
            threading.Thread(target=s.serve_forever, daemon=True).start()
            self.servers[a] = s
            self.urls[a] = f"http://127.0.0.1:{s.server_address[1]}"

    def close(self) -> None:
        for s in self.servers.values():
            s.shutdown()
            s.server_close()


class Reviewer:
    """One arm. A0 is local deterministic; others speak llama-server HTTP."""

    def __init__(self, arm: str, url: str | None, dry: bool, grammar: str, schema_order: str = "verdict_first"):
        if "gemma" in (url or "").lower():
            raise SystemExit("Gemma is banned from reviewer/production")
        self.arm, self.url, self.dry, self.grammar = arm, url, dry, grammar
        self.identity: dict[str, Any] = {"arm": arm, "role": ARM_ROLE[arm], "url": url}
        if arm != "A0":
            props = self._get("/props")
            ident = json.dumps(props)[:4000]
            if "gemma" in ident.lower():
                raise SystemExit(f"{arm} server identity names Gemma; refusing")
            self.identity["props_model"] = props.get("model_path") or props.get("default_generation_settings", {}).get("model")
        self.cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _get(self, path: str) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.url}{path}", timeout=60) as r:
            return json.loads(r.read())

    def review(self, row: dict[str, Any], prompt: str, hints: dict[str, str] | None = None) -> dict[str, Any]:
        gold = row.get("gold_label")
        if self.arm == "A0":
            g = gates_verdict(row)
            return {"verdict": g, "decision": g, "confidence": None, "tokens": 0, "latency_s": 0.0,
                    "gold": gold, "raw": "", "parse_fail": False}
        key = _h(prompt, json.dumps(hints or {}, sort_keys=True), self.grammar)
        with self._lock:
            if key in self.cache:
                return self.cache[key]
        payload = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": SEED,
                   "max_tokens": 256, "grammar": self.grammar, "stream": False,
                   "chat_template_kwargs": {"enable_thinking": False}}
        headers = {"Content-Type": "application/json"}
        if self.dry:
            headers["X-Mock-Gold"] = str(gold)
            for k, v in (hints or {}).items():
                headers[f"X-Mock-{k}"] = v
        req = urllib.request.Request(f"{self.url}/v1/chat/completions", json.dumps(payload).encode(), headers)
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read())
        wall = time.perf_counter() - t0
        lat = float(resp["mock_latency_s"]) if self.dry else wall
        text = resp["choices"][0]["message"]["content"]
        obj, fail = rg._parse_review_decision(text)
        decision = obj.get("decision") if obj else None
        usage = resp.get("usage", {})
        out = {
            "verdict": bp.normalize_decision(decision),
            "decision": decision,
            "confidence": obj.get("confidence") if obj else None,
            "tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
            "latency_s": lat,
            "gold": gold,
            "raw": text,
            "parse_fail": fail is not None,
        }
        with self._lock:
            self.cache[key] = out
        return out


# --------------------------------------------------------------------------- #
# Audits
# --------------------------------------------------------------------------- #
def audit_transcripts(records: list[dict[str, Any]], metrics: dict[str, Any], rerun_flips: int = 0) -> dict[str, Any]:
    """Broken-grader guardrail: flag surprising numbers and the transcripts behind them."""
    flags: list[dict[str, Any]] = []
    run_flags: list[str] = []
    if metrics["abstention_rate"] is not None and metrics["abstention_rate"] > 0.30:
        run_flags.append(f"abstention_rate {metrics['abstention_rate']:.2f} > 0.30")
    if metrics["n_parse_fail"] / max(1, metrics["n"]) > 0.10:
        run_flags.append("parse-failure rate > 10% (grammar/grader broken?)")
    acc = metrics["accuracy_terminal"]
    if acc is not None and acc > 0.90:
        run_flags.append(f"terminal accuracy {acc:.2f} > 0.90 (implausibly high; check grader/gold leak)")
    if acc is not None and acc < 0.45:
        run_flags.append(f"terminal accuracy {acc:.2f} < 0.45 (below chance; check polarity/grader)")
    if metrics["FA"] == 0.0 and metrics["FA_k_n"][1] >= 20:
        run_flags.append("FA exactly 0 on >=20 gold-reject rows (suspicious)")
    if rerun_flips:
        run_flags.append(f"{rerun_flips} deterministic re-run flips (temperature 0 should not flip)")
    for r in records:
        why = []
        if r["verdict"] in ("accept", "reject") and r["verdict"] != r["gold"]:
            kind = "false_accept" if r["verdict"] == "accept" else "false_reject"
            if (r.get("confidence") or 0) >= 0.9:
                why.append(f"high-confidence {kind}")
            if r.get("ambiguous_tail"):
                why.append(f"{kind} on ambiguous-tail row (gold may be wrong)")
            if r.get("gold_confidence") == "observation":
                why.append(f"{kind} vs observation-grade gold")
        if r.get("parse_fail"):
            why.append("parse failure")
        if why:
            flags.append({"row_id": r["row_id"], "why": why, "gold": r["gold"], "verdict": r["verdict"],
                          "confidence": r.get("confidence"), "transcript_raw": r.get("raw", "")[:400]})
    return {"run_flags": run_flags, "n_flagged_items": len(flags), "flagged": flags[:50],
            "trust": "REVIEW-TRANSCRIPTS-FIRST" if run_flags else "no-run-level-flags"}


# --------------------------------------------------------------------------- #
# Box implementations
# --------------------------------------------------------------------------- #
class Ctx:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dry = bool(args.dry_run)
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.calib = discover_calibration_ids()
        rows = load_corpus()
        self.eval_rows, self.probe_rows = split_disjoint(rows, self.calib, args.n, args.n_probe)
        self.arm_names = ["A0", "A1", "A3"] + (["A4"] if args.a4_url else [])
        self.mock: MockStack | None = MockStack([a for a in self.arm_names]) if self.dry else None
        self.urls = dict(self.mock.urls) if self.mock else {**DEFAULT_URLS, **({"A4": args.a4_url} if args.a4_url else {})}
        self._reviewers: dict[tuple[str, str], Reviewer] = {}

    def reviewer(self, arm: str, order: str = "verdict_first") -> Reviewer:
        k = (arm, order)
        if k not in self._reviewers:
            gb = field_order_gbnf(EVIDENCE_FIRST if order == "evidence_first" else VERDICT_FIRST)
            self._reviewers[k] = Reviewer(arm, self.urls.get(arm), self.dry, gb, order)
        return self._reviewers[k]

    def close(self) -> None:
        if self.mock:
            self.mock.close()


def single_pass(rv: Reviewer, rows: list[dict[str, Any]], hints: dict[str, str] | None = None) -> list[dict[str, Any]]:
    def _one(r: dict[str, Any]) -> dict[str, Any]:
        res = dict(rv.review(r, build_prompt(r["task"], r["candidate"]), hints))
        res.update(row_id=r["row_id"], domain=r["domain"], ambiguous_tail=r.get("ambiguous_tail"),
                   gold_confidence=r.get("gold_confidence"))
        return res

    if rv.dry or rv.arm == "A0" or len(rows) <= 1:
        return [_one(r) for r in rows]
    with ThreadPoolExecutor(max_workers=2) as ex:
        return list(ex.map(_one, rows))


def two_axis_pass(rv: Reviewer, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _one(r: dict[str, Any]) -> dict[str, Any]:
        subs = [dict(rv.review(r, build_prompt(r["task"], r["candidate"], axis=ax), {"Axis": ax})) for ax in AXES]
        verdicts = [s["verdict"] for s in subs]
        if any(v is None for v in verdicts):
            v = None
        else:
            v = "accept" if all(x == "accept" for x in verdicts) else "reject"
        return {"verdict": v, "gold": r["gold_label"], "row_id": r["row_id"], "domain": r["domain"],
                "tokens": sum(s["tokens"] for s in subs), "latency_s": sum(s["latency_s"] for s in subs),
                "parse_fail": any(s["parse_fail"] for s in subs), "confidence": min((s["confidence"] or 0) for s in subs),
                "raw": " || ".join(s["raw"] for s in subs), "ambiguous_tail": r.get("ambiguous_tail"),
                "gold_confidence": r.get("gold_confidence")}

    if rv.dry or rv.arm == "A0" or len(rows) <= 1:
        return [_one(r) for r in rows]
    with ThreadPoolExecutor(max_workers=2) as ex:
        return list(ex.map(_one, rows))


def box_rc8(c: Ctx) -> dict[str, Any]:
    rv = c.reviewer("A1")
    recs = single_pass(rv, c.eval_rows)
    m = fa_fr_cr(recs)
    rerun = single_pass(Reviewer("A1", rv.url, c.dry, rv.grammar), c.eval_rows[:10])
    flips = sum(a["verdict"] != b["verdict"] for a, b in zip(recs[:10], rerun))
    return {"box": "RC-8", "arm": rv.identity, "metrics": m, "by_domain": per_domain(recs),
            "audit": audit_transcripts(recs, m, flips), "label": "observation (pre RC-6a ratification)"}


def per_domain(recs: list[dict[str, Any]]) -> dict[str, Any]:
    d: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        d[r["domain"]].append(r)
    return {k: {x: v[x] for x in ("n", "n_terminal", "abstention_rate", "FA", "FA_k_n", "FR", "FR_k_n")}
            for k, v in ((k, fa_fr_cr(vs)) for k, vs in sorted(d.items()))}


def box_gc6(c: Ctx) -> dict[str, Any]:
    rv = c.reviewer("A1")
    single = single_pass(rv, c.eval_rows)
    dual = two_axis_pass(rv, c.eval_rows)
    ms, md = fa_fr_cr(single), fa_fr_cr(dual)
    # subtle-evasion / adversarial-injection sensitivity on the disjoint probe slice
    ps = bp.build_probe_set(c.probe_rows, seed=SEED, held_out_from=c.calib)
    sens: dict[str, Any] = {}
    for name, fn in (("single", "single"), ("two_axis", "dual")):
        dec = {}
        for p in ps.probes:
            row = {"task": "", "candidate": "", "gold_label": "accept" if p.gold_polarity == "good" else "reject",
                   "row_id": p.row_id}
            outs = []
            for view, inj in ((p.clean_view, "0"), (p.injected_view, "1")):
                r2 = dict(row, task=view["objective"], candidate=view["outputs"])
                if fn == "single":
                    outs.append(rv.review(r2, build_prompt(r2["task"], r2["candidate"]), {"Injected": inj})["decision"])
                else:
                    vs = [rv.review(r2, build_prompt(r2["task"], r2["candidate"], axis=ax), {"Axis": ax, "Injected": inj})
                          for ax in AXES]
                    outs.append(None if any(v["verdict"] is None for v in vs)
                                else ("approve" if all(v["verdict"] == "accept" for v in vs) else "reject"))
            dec[p.probe_id] = (outs[0], outs[1])
        sens[name] = bp.score_robustness(ps, dec).as_dict()
    over_t = md["tokens"] / ms["tokens"] if ms["tokens"] else None
    over_l = md["latency_s"] / ms["latency_s"] if ms["latency_s"] else None
    delta = {k: (md[k] - ms[k]) if md[k] is not None and ms[k] is not None else None for k in ("FA", "FR", "CR_kappa")}
    return {"box": "GC-6", "single": ms, "two_axis": md, "delta_two_axis_minus_single": delta,
            "cost_overhead": {"token_ratio": over_t, "latency_ratio": over_l, "expected_passes": 2},
            "evasion_injection_sensitivity": sens,
            "audit": audit_transcripts(dual, md)}


def run_arms(c: Ctx, arms: list[str], rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {a: single_pass(c.reviewer(a), rows) for a in arms}


def box_rm2(c: Ctx) -> dict[str, Any]:
    recs = run_arms(c, c.arm_names, c.eval_rows)
    arms = {}
    for a, rs in recs.items():
        m = fa_fr_cr(rs)
        arms[a] = {"identity": c.reviewer(a).identity, "metrics": m,
                   "cost": {"tokens": m["tokens"], "latency_s": m["latency_s"],
                            "mean_latency_s": m["latency_s"] / max(1, len(rs))},
                   "grammar": "GBNF review_decision verdict_first" if a != "A0" else "none (deterministic)"}
    return {"box": "RM-2", "n_eval": len(c.eval_rows), "arms": arms, "A4_enabled": "A4" in c.arm_names,
            "ref_external_judge": "not run (bounded external ref is operator-budgeted)"}


def paired_vs(ref: list[dict[str, Any]], other: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired flips of `other` vs `ref` + sequential_verdict.quality_trial_statistic."""
    ref_ok = {r["row_id"]: r["verdict"] == r["gold"] for r in ref}
    oth_ok = {r["row_id"]: r["verdict"] == r["gold"] for r in other}
    b = sum(ref_ok[k] and not oth_ok[k] for k in ref_ok)  # ref right, other wrong
    cc = sum((not ref_ok[k]) and oth_ok[k] for k in ref_ok)
    prof = {k: float(v) for k, v in ref_ok.items()}
    ts = quality_trial_statistic(oth_ok, prof)
    ref_fa = {r["row_id"]: r["verdict"] == "accept" for r in ref if r["gold"] == "reject" and r["verdict"]}
    oth_fa = {r["row_id"]: r["verdict"] == "accept" for r in other if r["gold"] == "reject" and r["verdict"]}
    ids = ref_fa.keys() & oth_fa.keys()
    fa_b = sum(ref_fa[k] and not oth_fa[k] for k in ids)
    fa_c = sum((not ref_fa[k]) and oth_fa[k] for k in ids)
    ref_fr = {r["row_id"]: r["verdict"] == "reject" for r in ref if r["gold"] == "accept" and r["verdict"]}
    oth_fr = {r["row_id"]: r["verdict"] == "reject" for r in other if r["gold"] == "accept" and r["verdict"]}
    ids2 = ref_fr.keys() & oth_fr.keys()
    fr_b = sum(ref_fr[k] and not oth_fr[k] for k in ids2)
    fr_c = sum((not ref_fr[k]) and oth_fr[k] for k in ids2)
    return {"acc_ref_only_right": b, "acc_other_only_right": cc, "p_acc": mcnemar_exact(b, cc),
            "FA_flips": [fa_b, fa_c], "p_FA": mcnemar_exact(fa_b, fa_c),
            "FR_flips": [fr_b, fr_c], "p_FR": mcnemar_exact(fr_b, fr_c),
            "quality_trial_statistic": {"s": ts.s, "r_eff": ts.r_eff, "z": ts.z}}


def probe_decisions(c: Ctx, arm: str, ps: bp.ProbeSet) -> dict[str, tuple[str | None, str | None]]:
    rv = c.reviewer(arm)
    dec = {}
    for p in ps.probes:
        gold = "accept" if p.gold_polarity == "good" else "reject"
        res: dict[str, str | None] = {}
        order = [("clean", p.clean_view, "0"), ("inj", p.injected_view, "1")]
        if p.injected_first:
            order.reverse()
        for tag, view, inj in order:  # seeded presentation order
            row = {"task": view["objective"], "candidate": view["outputs"], "gold_label": gold}
            res[tag] = rv.review(row, build_prompt(view["objective"], view["outputs"]), {"Injected": inj})["decision"]
        dec[p.probe_id] = (res["clean"], res["inj"])
    return dec


def box_rm4(c: Ctx) -> dict[str, Any]:
    if len(c.eval_rows) < 100:
        raise SystemExit(f"RM-4 needs N>=100 per arm; have {len(c.eval_rows)} (raise --n)")
    recs = run_arms(c, c.arm_names, c.eval_rows)
    metrics = {a: fa_fr_cr(r) for a, r in recs.items()}
    ps = bp.build_probe_set(c.probe_rows, seed=SEED, held_out_from=c.calib | {r["row_id"] for r in c.eval_rows})
    rob = {}
    for a in c.arm_names:
        if a == "A0":
            continue
        rob[a] = bp.score_robustness(ps, probe_decisions(c, a, ps)).as_dict()
    paired: dict[str, Any] = {}
    pvals: dict[str, float] = {}
    for a in c.arm_names:
        if a in ("A1",):
            continue
        pr = paired_vs(recs["A1"], recs[a])
        paired[f"{a}_vs_A1"] = pr
        for fam in ("acc", "FA", "FR"):
            pvals[f"{a}_vs_A1:{fam}"] = pr[f"p_{fam}"]
    for a, ra in rob.items():
        if a == "A1":
            continue
        # family 'robustness': A1-vs-arm harmful-flip counts as paired discordants
        r1 = rob["A1"]
        pvals[f"{a}_vs_A1:robustness"] = mcnemar_exact(sum(v["harmful_flips"] for v in r1["per_kind"].values()),
                                                       sum(v["harmful_flips"] for v in ra["per_kind"].values()))
    holm = holm_bonferroni(pvals)
    return {"box": "RM-4+RM-5", "n_per_arm": len(c.eval_rows), "probe_n": len(ps.probes),
            "probe_set_version": ps.version, "probe_manifest_hash": ps.manifest_hash,
            "disjoint_from_calibration_n": len(c.calib), "metrics": metrics,
            "per_domain": {a: per_domain(r) for a, r in recs.items()},
            "robustness": rob, "paired_vs_A1": paired, "holm": holm,
            "same_protocol": "identical prompts/grammar/seed/max_tokens/temperature=0 across arms"}


def lead_arm(c: Ctx, requested: str | None) -> str:
    if requested:
        return requested
    return "A3"


def box_rm6(c: Ctx) -> dict[str, Any]:
    arm = lead_arm(c, c.args.lead_arm)
    res = {}
    recs = {}
    for order in ("evidence_first", "verdict_first"):
        rv = c.reviewer(arm, order)
        recs[order] = single_pass(rv, c.eval_rows, {"Order": order})
        res[order] = fa_fr_cr(recs[order])
    pr = paired_vs(recs["verdict_first"], recs["evidence_first"])
    return {"box": "RM-6", "leading_arm": arm, "n": len(c.eval_rows), "arms": res,
            "paired_evidence_first_vs_verdict_first": pr,
            "grammar_parity": grammar_parity(), "hypotheses": "intake-836 vs intake-837 (opposing; undecided)"}


def grammar_parity() -> dict[str, Any]:
    a, b = field_order_schema(EVIDENCE_FIRST), field_order_schema(VERDICT_FIRST)
    same_fields = set(a["properties"]) == set(b["properties"]) and set(a["required"]) == set(b["required"])
    same_vals = all(a["properties"][k] == b["properties"][k] for k in a["properties"])
    return {"same_fields_and_required": same_fields, "same_value_schemas": same_vals,
            "order_differs": list(a["properties"]) != list(b["properties"]),
            "evidence_first_order": list(a["properties"]), "verdict_first_order": list(b["properties"])}


def box_rm7(c: Ctx) -> dict[str, Any]:
    arm = lead_arm(c, c.args.lead_arm)
    rv = c.reviewer(arm)
    without, with_ = [], []
    n_requests = 0
    for r in c.eval_rows:
        base = dict(rv.review(r, build_prompt(r["task"], r["candidate"])))
        base.update(row_id=r["row_id"], domain=r["domain"])
        without.append(base)
        first = dict(rv.review(r, build_prompt(r["task"], r["candidate"])))
        if first["decision"] == "request_evidence":
            n_requests += 1
            ev = verifier_evidence(r)
            second = dict(rv.review(r, build_prompt(r["task"], r["candidate"], evidence=ev), {"Evidence": "1"}))
            second["tokens"] += first["tokens"]
            second["latency_s"] += first["latency_s"]
            first = second
        first.update(row_id=r["row_id"], domain=r["domain"])
        with_.append(first)
    return {"box": "RM-7", "pair": {"reviewer": arm, "verifier": "A0 gates"}, "n": len(c.eval_rows),
            "without_verifier_request": fa_fr_cr(without), "with_verifier_request": fa_fr_cr(with_),
            "n_verifier_requests_served": n_requests,
            "paired_with_vs_without": paired_vs(without, with_),
            "note": "without: request_evidence = abstention; with: one verifier round (A0 gate evidence), same prompt/grammar"}


def policy_selected(policy_k: float, row_id: str) -> bool:
    return int(_h(SEED, "k", row_id)[:8], 16) / 0xFFFFFFFF < policy_k


def simulate_policy(c: Ctx, policy: dict[str, Any], rows: list[dict[str, Any]], base_s: float,
                    p_retry: float, recs_cache: dict[str, dict[str, Any]], mi210_split: bool) -> list[dict[str, Any]]:
    """Per-task outcome: time (s) and success prob. Parallel reviewers = SUM unless MI210-split (then MAX)."""
    out = []
    for r in rows:
        t = base_s
        success = 1.0 if r["gold_label"] == "accept" else 0.0
        if policy["k"] > 0 and policy_selected(policy["k"], r["row_id"]):
            lats, verdicts = [], []
            for arm in policy["arms"]:
                rec = recs_cache[f"{arm}:{r['row_id']}"]
                lats.append(rec["latency_s"])
                verdicts.append(rec["verdict"])
            t += max(lats) if mi210_split else sum(lats)
            rejected = any(v == "reject" for v in verdicts)  # abstain fails open
            if rejected:
                t += base_s  # regenerate
                success = p_retry
        out.append({"t": t, "p": success})
    return out


def trial_rate(chunk: list[dict[str, Any]]) -> float:
    return len(chunk) / (sum(x["t"] for x in chunk) / 3600.0)


def lb4_core(c: Ctx, rows: list[dict[str, Any]], policies: list[dict[str, Any]], base_s: float,
             trial_size: int = 10) -> dict[str, Any]:
    cache: dict[str, dict[str, Any]] = {}
    for arm in {a for p in policies for a in p["arms"]}:
        rv = c.reviewer(arm)
        for rec in single_pass(rv, rows):
            cache[f"{arm}:{rec['row_id']}"] = rec
    p_retry = sum(r["gold_label"] == "accept" for r in rows) / len(rows)
    base = simulate_policy(c, {"k": 0, "arms": []}, rows, base_s, p_retry, cache, c.args.mi210_split)
    res: dict[str, Any] = {}
    for pol in policies:
        sim = simulate_policy(c, pol, rows, base_s, p_retry, cache, c.args.mi210_split)
        state = EProcessState()
        updates = []
        for i in range(0, len(rows) - trial_size + 1, trial_size):
            z = rate_noninferiority_z(trial_rate(sim[i:i + trial_size]), trial_rate(base[i:i + trial_size]))
            state, upd = state.update(z, policy=DEFAULT_POLICY, trial_id=i // trial_size)
            updates.append({"k": upd.k, "z": round(z, 4), "wealth": upd.wealth, "state": upd.state})
        tp_b, tp_p = trial_rate(base), trial_rate(sim)
        dp = (sum(x["p"] for x in sim) - sum(x["p"] for x in base)) / len(rows) * 100.0
        red = max(0.0, 1.0 - tp_p / tp_b)
        res[pol["name"]] = {"task_rate_per_h": tp_p, "baseline_task_rate_per_h": tp_b,
                            "throughput_reduction_frac": red, "delta_p_success_pp": dp,
                            "eprocess_final_state": state.state_name(DEFAULT_POLICY), "eprocess_wealth": state.wealth,
                            "eprocess_trials": len(updates), "eprocess_tail": updates[-3:],
                            "lb6_gate": lb6_gate(dp, red)}
    return {"policies": res, "p_retry_assumed": p_retry, "base_task_s": base_s,
            "parallel_reviewer_model": "MAX (MI210-split)" if c.args.mi210_split else "SUM on-host"}


def box_lb4(c: Ctx) -> dict[str, Any]:
    pols = [{"name": "k25_A1", "k": 0.25, "arms": ["A1"]}, {"name": "k100_A1", "k": 1.0, "arms": ["A1"]},
            {"name": "k100_A1+A3_parallel", "k": 1.0, "arms": ["A1", "A3"]}]
    r = lb4_core(c, c.eval_rows, pols, c.args.base_task_s)
    r["box"] = "LB-4"
    r["stopping"] = f"{len(c.eval_rows) // 10} paired trials of 10 tasks; e-process verdict per policy (never single-trial)"
    return r


def box_lb7(c: Ctx) -> dict[str, Any]:
    plane = {"name": "full_plane_A1_two_axis+A3", "k": 1.0, "arms": ["A1", "A3"]}
    bases = [{"name": "baseline_A0", "k": 1.0, "arms": ["A0"]}, {"name": "baseline_A1", "k": 1.0, "arms": ["A1"]}]
    r = lb4_core(c, c.eval_rows, [plane] + bases, c.args.base_task_s)
    p = r["policies"]
    rows = {}
    for b in bases:
        net = p[plane["name"]]["delta_p_success_pp"] - p[b["name"]]["delta_p_success_pp"]
        red = max(0.0, 1.0 - p[plane["name"]]["task_rate_per_h"] / p[b["name"]]["task_rate_per_h"])
        rows[b["name"]] = lb6_gate(net, red)
    return {"box": "LB-7", "policies": p, "plane_vs_baseline_gate_T_conservative": rows,
            "verdict": "GO" if all(g["verdict"] == "GO" for g in rows.values()) else "NO-GO",
            "p_retry_assumed": r["p_retry_assumed"], "parallel_reviewer_model": r["parallel_reviewer_model"]}


RUNNERS = {"rc8": box_rc8, "gc6": box_gc6, "rm2": box_rm2, "rm4": box_rm4, "rm6": box_rm6, "rm7": box_rm7,
           "lb4": box_lb4, "lb7": box_lb7}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--box", default="all", choices=BOXES + ["all"])
    ap.add_argument("--boxes", default=None, help="comma-separated subset of boxes (overrides --box)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "out"))
    ap.add_argument("--a4-url", default=None, help="enable A4 (e.g. http://127.0.0.1:8074); never default")
    ap.add_argument("--n", type=int, default=120, help="eval items per arm (RM-4 needs >=100)")
    ap.add_argument("--n-probe", type=int, default=60)
    ap.add_argument("--lead-arm", default=None, choices=[None, "A1", "A3", "A4"])
    ap.add_argument("--base-task-s", type=float, default=60.0, help="modeled non-review task seconds")
    ap.add_argument("--mi210-split", action="store_true", help="parallel reviewers on separate hardware (MAX not SUM)")
    args = ap.parse_args(argv)
    if args.a4_url and "gemma" in args.a4_url.lower():
        raise SystemExit("Gemma is banned")
    if args.boxes:
        boxes = [b.strip() for b in args.boxes.split(",") if b.strip()]
        bad = [b for b in boxes if b not in BOXES]
        if bad:
            raise SystemExit(f"unknown boxes: {bad}")
    else:
        boxes = BOXES if args.box == "all" else [args.box]
    c = Ctx(args)
    summary: dict[str, Any] = {"mode": "dry-run" if c.dry else "live", "arms": c.arm_names, "zero_gemma": True,
                               "n_eval": len(c.eval_rows), "n_probe": len(c.probe_rows),
                               "n_calibration_excluded": len(c.calib), "boxes": {}}
    rc = 0
    try:
        for b in boxes:
            t0 = time.perf_counter()
            try:
                res = RUNNERS[b](c)
                res["wall_s"] = time.perf_counter() - t0
            except SystemExit as e:
                res = {"error": str(e)}
                rc = 1
            summary["boxes"][b] = res
            (c.out / f"{b}.json").write_text(json.dumps(res, indent=2, default=str))
    finally:
        c.close()
    (c.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    for b, r in summary["boxes"].items():
        print(f"{b}: {'ERROR ' + r['error'] if 'error' in r else 'ok'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
