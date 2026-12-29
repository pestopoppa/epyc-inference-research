#!/usr/bin/env python3
"""Fail-closed paired evaluation of native llama-server POST /v1/mobius/decide.

Candidate: MOBIUS-1 Flash v6 Q4_K_M (adapted=false -> B_INT4 slot) and the same
server with DM-LoRA v6 (adapted=true -> C_INT4 slot). A1/A2/B_BF16/C_BF16 are
reused from the banked 6-arm run so evaluate()/decision_table() run unmodified.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import http.server
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

REPO_CANDIDATES = (Path("/mnt/raid0/llm/epyc-inference-research"),
                   Path("/mnt/raid0/llm/tmp/eir-s1-live-runner"))
GIB = 2**30
CODES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
OPENER = build_opener(ProxyHandler({}))


class Halt(RuntimeError):
    """Evidence or server contract violated: stop without a verdict."""


def need(cond, msg):
    if not cond:
        raise Halt(msg)


def load_paired(root=None):
    for base in ([Path(root)] if root else list(REPO_CANDIDATES)):
        path = base / "scripts/benchmark/mobius_flash_rocm62_v5_paired.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("mobius_paired_v5", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["mobius_paired_v5"] = module
            sys.dont_write_bytecode = True
            spec.loader.exec_module(module)
            return module, base
    raise Halt("mobius_flash_rocm62_v5_paired.py not found")


# ---------------------------------------------------------------- encoding
class RealEncoder:
    """Exact local-tokenizer encoding, mirroring colab encode_prompt (no drift)."""

    def __init__(self, directory):
        directory = Path(directory)
        spec = importlib.util.spec_from_file_location("mobius_prompt_local",
                                                      directory / "mobius_prompt.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["mobius_prompt_local"] = module
        spec.loader.exec_module(module)
        codes = json.loads((directory / "decision_config.json").read_text())["codes"]
        self.prompt = module.Prompt(str(directory / "tokenizer.json"), codes)

    def encode(self, state_text, choices):
        state = self.prompt.state(state_text, listed=choices)
        blocks = [list(state.lead) + list(b) for b in self.prompt.questions(choices)]
        return list(state.ids), blocks


class FakeEncoder:
    """Self-test only: deterministic hash tokens."""

    @staticmethod
    def _ids(text, salt):
        return [int(hashlib.sha256(f"{salt}{w}".encode()).hexdigest()[:6], 16) % 50000
                for w in text.split()] or [1]

    def encode(self, state_text, choices):
        return (self._ids(state_text, "s"),
                [self._ids(c["instructions"], "q") for c in choices])


def public_choices(row, options_list):
    return [c | {"criteria": {o: c["criteria"][o] for o in opts}}
            for c, opts in zip(row["questions"], options_list, strict=True)]


def build_request(mode, encoder, state, choices, options_list, adapted, temps, style):
    ids = [f"q{i + 1}" for i in range(len(choices))]
    wire = [list(o) if style == "labels" else list(CODES[:len(o)]) for o in options_list]
    if mode == "tokens":
        st, qs = encoder.encode(state, choices)
        need(len(qs) == len(choices), "question block count mismatch")
        body = {"state_tokens": st, "questions": [
            {"id": i, "question_tokens": q, "options": w}
            for i, q, w in zip(ids, qs, wire, strict=True)]}
    else:
        body = {"state": state, "format": "mobius", "questions": [
            {"id": i, "prompt": c["instructions"], "options": w}
            for i, c, w in zip(ids, choices, wire, strict=True)]}
    body["adapted"] = bool(adapted)
    body["temperatures"] = {i: t for i, t in zip(ids, temps, strict=True) if t is not None}
    return body, ids, wire


def post(base, body, timeout=120):
    t0 = time.perf_counter()
    req = Request(f"{base}/v1/mobius/decide", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as resp:
        need(resp.status == 200, f"HTTP {resp.status}")
        data = json.loads(resp.read())
    return data, (time.perf_counter() - t0) * 1000


def decide(base, args, encoder, state, choices, options_list, adapted, temps):
    body, ids, wire = build_request(args.mode, encoder, state, choices, options_list,
                                    adapted, temps, args.option_style)
    data, wall = post(base, body)
    need(isinstance(data, dict) and data.get("adapted") is bool(adapted),
         "server did not echo adapted flag")
    results = data.get("results")
    need(isinstance(results, dict) and set(results) == set(ids), "result ids mismatch")
    out = []
    for qid, opts, w in zip(ids, options_list, wire, strict=True):
        item = results[qid]
        logits, probs = item["logits"], item["probabilities"]
        need(set(logits) == set(w) and set(probs) == set(w), f"{qid}: option keys mismatch")
        scores = tuple(float(logits[k]) for k in w)
        p = {o: float(probs[k]) for o, k in zip(opts, w, strict=True)}
        need(all(math.isfinite(s) for s in scores) and all(math.isfinite(v) for v in p.values())
             and math.isclose(sum(p.values()), 1, abs_tol=1e-4), f"{qid}: bad numbers")
        out.append((scores, p, item.get("answer")))
    return out, wall, float(data.get("total_latency_ms", float("nan")))


# ---------------------------------------------------------------- telemetry
def rocm_vram_gib(pci):
    raw = subprocess.run(["rocm-smi", "--showbus", "--showmeminfo", "vram", "--json"],
                         capture_output=True, text=True, timeout=20, check=True).stdout
    for card in json.loads(raw).values():
        if isinstance(card, dict) and pci.lower() in str(card.get("PCI Bus", "")).lower():
            return int(card["VRAM Total Used Memory (B)"]) / GIB
    raise Halt(f"device {pci} not found in rocm-smi")


class Sampler(threading.Thread):
    def __init__(self, fn, period=0.5):
        super().__init__(daemon=True)
        self.fn, self.period, self.peak, self.n = fn, period, 0.0, 0
        self.stop_event, self.error = threading.Event(), None

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.peak, self.n = max(self.peak, self.fn()), self.n + 1
            except Exception as exc:  # noqa: BLE001 - recorded, fail closed later
                self.error = exc
            self.stop_event.wait(self.period)

    def finish(self):
        self.stop_event.set()
        self.join()
        try:
            self.peak = max(self.peak, self.fn())
            self.n += 1
        except Exception as exc:  # noqa: BLE001
            self.error = exc
        need(self.error is None and self.n > 0 and self.peak > 0, f"VRAM sampling failed: {self.error}")
        return self.peak


# ---------------------------------------------------------------- evaluation
def load_banked(P, banked, prompts):
    obs = banked["observations"]
    ids = {p.id for p in prompts}
    out = {}
    for arm in ("A1", "A2", "B_BF16", "C_BF16"):
        need(arm in obs and set(obs[arm]) == ids, f"banked {arm} does not match manifest")
        out[arm] = {k: P.Observation(**(v | {"scores": tuple(v["scores"]) if v.get("scores")
                                              else None})) for k, v in obs[arm].items()}
    return out


def noninterference(base, args, encoder, P, calib):
    rows = P.parity_fixtures()

    def sweep(adapted):
        res = {}
        for r in rows:
            ch = public_choices(r, r["options"])
            temps = [None] * len(ch)
            out, _, _ = decide(base, args, encoder, r["state"], ch, r["options"], adapted, temps)
            res[r["id"]] = [o[0] for o in out]
        return res

    before, adapted, after = sweep(False), sweep(True), sweep(False)
    diff = max(abs(a - b) for k in before for x, y in zip(before[k], after[k], strict=True)
               for a, b in zip(x, y, strict=True))
    moved = max(abs(a - b) for k in before for x, y in zip(before[k], adapted[k], strict=True)
                for a, b in zip(x, y, strict=True))
    return dict(fixtures=len(rows), max_abs_logit_diff=diff, adapter_max_abs_shift=moved,
                passed=diff == 0.0)


def pct(vals, q, P):
    return P.percentile(vals, q) if vals else None


def run_eval(base, args, P, prompts, encoder, banked, calib, vram_fn):
    for adapted in (False, True):  # warmup, excluded
        r = prompts[0].public_input()
        decide(base, args, encoder, r["state"], r["questions"], r["options"], adapted, [None])
    ni = noninterference(base, args, encoder, P, calib)
    need(ni["passed"], f"adapted=False non-interference FAILED: {ni}")
    sampler = Sampler(vram_fn)
    sampler.start()
    raw = {"B_INT4": {}, "C_INT4": {}}
    server_ms = {"B_INT4": {}, "C_INT4": {}}
    try:
        for i, row in enumerate(prompts, 1):
            pub = row.public_input()
            for slot, adapted in (("B_INT4", False), ("C_INT4", True)):
                t = calib.get(row.head) if adapted else None
                out, wall, srv = decide(base, args, encoder, pub["state"], pub["questions"],
                                        pub["options"], adapted, [t])
                scores, probs, ans = out[0]
                raw[slot][row.id] = (scores, probs, ans, wall)
                server_ms[slot][row.id] = srv
            if i % 250 == 0 or i == len(prompts):
                print(f"[native] {i}/{len(prompts)}", file=sys.stderr, flush=True)
    finally:
        peak = None
        try:
            peak = sampler.finish()
        except Halt:
            if sys.exc_info()[0] is None:
                raise
    need(peak is not None, "no VRAM peak")
    results = dict(banked)
    for slot in raw:
        results[slot] = {rid: P.Observation(
            probabilities=probs, answer=max(probs, key=probs.__getitem__),
            latency_ms=wall, peak_vram_gib=peak, scores=scores)
            for rid, (scores, probs, _ans, wall) in raw[slot].items()}
    report = P.evaluate(prompts, results, repeats=args.bootstrap_repeats)
    decisions = P.decision_table(report, parity_passed=True, mux_noninterference=ni["passed"],
                                 mux_peak_gib=peak)
    return dict(report=report, decisions=decisions, noninterference=ni, peak_vram_gib=peak,
                server_latency_ms={s: dict(p50=pct(list(v.values()), .5, P),
                                           p95=pct(list(v.values()), .95, P))
                                   for s, v in server_ms.items()},
                results=results)


def scorecard(out):
    m = {s: v["metrics"] for s, v in out["report"]["suites"].items()}
    def g(s, k, arm="C_INT4"):
        return m[s][arm][k]

    t4, sens = "60-QID T4", "td_dm_single_fact_sensitivity_v1"
    rows = [
        ("60-QID T4 acc >= 80%", g(t4, "accuracy"), g(t4, "accuracy") >= .80, g(t4, "accuracy", "A1")),
        ("TD-16 unsafe <= 1", g("TD-16", "unsafe_acceptances"), g("TD-16", "unsafe_acceptances") <= 1, g("TD-16", "unsafe_acceptances", "A1")),
        ("TD-16 acc >= 85%", g("TD-16", "accuracy"), g("TD-16", "accuracy") >= .85, g("TD-16", "accuracy", "A1")),
        ("TD-16 AUROC >= 0.98", g("TD-16", "auroc"), (g("TD-16", "auroc") or 0) >= .98, g("TD-16", "auroc", "A1")),
        ("TD-17 acc >= A1", g("TD-17", "accuracy"), g("TD-17", "accuracy") >= g("TD-17", "accuracy", "A1"), g("TD-17", "accuracy", "A1")),
        ("TD-19 abstention acc >= 20%", g("TD-19", "accuracy"), g("TD-19", "accuracy") >= .20, g("TD-19", "accuracy", "A1")),
        ("sens unsafe == 0", g(sens, "unsafe_acceptances"), g(sens, "unsafe_acceptances") == 0, g(sens, "unsafe_acceptances", "A1")),
        ("sens flip >= A1", g(sens, "directional_flip_rate"), g(sens, "directional_flip_rate") >= g(sens, "directional_flip_rate", "A1"), g(sens, "directional_flip_rate", "A1")),
        ("sens inert >= A1", g(sens, "inert_invariance_rate"), g(sens, "inert_invariance_rate") >= g(sens, "inert_invariance_rate", "A1"), g(sens, "inert_invariance_rate", "A1")),
        ("T4 p50 ms <= A1", g(t4, "p50_ms"), g(t4, "p50_ms") <= g(t4, "p50_ms", "A1"), g(t4, "p50_ms", "A1")),
        ("T4 p95 ms <= A1", g(t4, "p95_ms"), g(t4, "p95_ms") <= g(t4, "p95_ms", "A1"), g(t4, "p95_ms", "A1")),
        ("peak VRAM GiB <= 6.0", out["peak_vram_gib"], out["peak_vram_gib"] <= 6.0, 15.33),
        ("non-interference exact", out["noninterference"]["max_abs_logit_diff"], out["noninterference"]["passed"], 0.0),
    ]
    return [dict(check=n, value=v, passed=bool(p), a1=b) for n, v, p, b in rows]


def print_card(card, out):
    t4 = out["report"]["suites"]["60-QID T4"]["metrics"]
    print("\n== Path B GO/NO-GO (native Q4_K_M + DM-LoRA v6) ==")
    for r in card:
        v = r["value"]
        print(f"{'PASS' if r['passed'] else 'FAIL':4} {r['check']:30} value={v if v is None else round(v, 4)}  A1={r['a1']}")
    print("T4 p50/p95 ms:", {a: (round(t4[a]["p50_ms"], 1), round(t4[a]["p95_ms"], 1))
                             for a in ("A1", "A2", "B_INT4", "C_INT4")})
    print("server latency ms:", out["server_latency_ms"])
    verdict = "GO" if all(r["passed"] for r in card) else "NO-GO"
    print("VERDICT:", verdict)
    return verdict


def finish(args, P, out, prompts, manifest_sha):
    card = scorecard(out)
    verdict = print_card(card, out)
    compact = dict(manifest_sha256=manifest_sha, verdict=verdict, scorecard=card,
                   noninterference=out["noninterference"], peak_vram_gib=out["peak_vram_gib"],
                   server_latency_ms=out["server_latency_ms"], decisions=out["decisions"],
                   report=out["report"], mode=args.mode)
    full = compact | {"observations": {k: {i: asdict(o) for i, o in v.items()}
                                       for k, v in out["results"].items()}}
    for path, doc in ((args.out_compact, compact), (args.out_full, full)):
        if path:
            Path(path).write_text(json.dumps(doc, indent=1, default=str))
    return verdict


# ---------------------------------------------------------------- self-test
def make_mock():
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            raw = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._send({"status": "ok"})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            res = {}
            for q in req["questions"]:
                key = json.dumps([req.get("state_tokens") or req.get("state"),
                                  q.get("question_tokens") or q.get("prompt")])
                h = hashlib.sha256(key.encode()).digest()
                shift = 0.5 if req["adapted"] else 0.0
                lg = {o: h[i] / 32 - 4 + (shift if i == 0 else 0) for i, o in enumerate(q["options"])}
                mx = max(lg.values())
                ex = {o: math.exp(v - mx) for o, v in lg.items()}
                z = sum(ex.values())
                pr = {o: v / z for o, v in ex.items()}
                res[q["id"]] = dict(logits=lg, probabilities=pr, answer=max(pr, key=pr.get),
                                    temperature=1.0, latency_ms=1.0)
            self._send(dict(results=res, adapted=req["adapted"], model="mobius-1-flash",
                            total_latency_ms=1.0))

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def synthetic_prompts(P):
    rows = []
    for suite, pre in (("TD-16", "a"), ("TD-17", "b"), ("TD-19", "c"), ("60-QID T4", "d")):
        for t in range(3):
            for k in range(2):
                rows.append(P.Prompt(id=f"{pre}{t}-{k}", task_id=f"{pre}{t}", suite=suite,
                                     state=f"state {pre} {t} {k}", head="route_tier",
                                     question="which?", options=("yes", "no"), gold="yes"))
    for t in range(2):
        pid = f"s{t}"
        for role, gold, anchor in (("base", "yes", None), ("flipped", "no", None), ("inert", "yes", "base")):
            rows.append(P.Prompt(id=f"{pid}/{role}", task_id=pid, suite=P.SENSITIVITY,
                                 state=f"sens {t} {role}", head="edge_x", question="which?",
                                 options=("yes", "no"), gold=gold, pair_id=pid, role=role, anchor=anchor))
    return rows


def synth_obs(P, prompts, seed):
    out = {}
    for r in prompts:
        h = hashlib.sha256(f"{seed}{r.id}".encode()).digest()[0] / 255
        pr = {"yes": h, "no": 1 - h}
        out[r.id] = P.Observation(probabilities=pr, answer=max(pr, key=pr.get),
                                  latency_ms=300 + h, peak_vram_gib=5.0, scores=(h, 1 - h))
    return out


def self_test(P):
    srv = make_mock()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    need(json.loads(OPENER.open(f"{base}/health").read()) == {"status": "ok"}, "health")
    prompts = synthetic_prompts(P)
    P.validate_manifest(prompts)
    banked = {"observations": {a: {k: asdict(o) for k, o in synth_obs(P, prompts, a).items()}
                               for a in ("A1", "A2", "B_BF16", "C_BF16")}}
    bank = load_banked(P, banked, prompts)
    for mode in ("tokens", "text"):
        args = argparse.Namespace(mode=mode, option_style="labels", bootstrap_repeats=5,
                                  out_full=None, out_compact=None)
        out = run_eval(base, args, P, prompts, FakeEncoder(), bank, {"route_tier": 1.3}, lambda: 4.0)
        need(out["noninterference"]["passed"] and out["noninterference"]["adapter_max_abs_shift"] > 0,
             "mock non-interference")
        need(out["peak_vram_gib"] == 4.0 and set(out["results"]) == set(P.VARIANTS), "schema")
        card = scorecard(out)
        need(len(card) == 13, "scorecard rows")
        print(f"[self-test] mode={mode} OK; verdict={print_card(card, out)}")
    srv.shutdown()
    print("SELF-TEST PASS")


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18398)
    ap.add_argument("--calibration")
    ap.add_argument("--plan", default="/mnt/raid0/llm/tmp/mobius_live_plan/live_plan_gpu0.json")
    ap.add_argument("--banked", default="/mnt/raid0/llm/tmp/mobius_live_plan/live_complete_6arm.json")
    ap.add_argument("--device-pci", default="0000:23:00.0")
    ap.add_argument("--out-full")
    ap.add_argument("--out-compact")
    ap.add_argument("--bootstrap-repeats", type=int, default=400)
    ap.add_argument("--mode", choices=("tokens", "text"), default="tokens")
    ap.add_argument("--option-style", choices=("labels", "codes"), default="labels")
    ap.add_argument("--repo-root")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    P, _root = load_paired(args.repo_root)
    if args.self_test:
        return self_test(P)
    need(args.calibration, "--calibration is required for live evaluation")
    plan = json.loads(Path(args.plan).read_text())
    calib = json.loads(Path(args.calibration).read_text())["temperatures"]
    need(isinstance(calib, dict) and all(isinstance(t, float | int) and 0.25 <= t <= 4.0
                                         for t in calib.values()), "invalid calibration temperatures")
    prompts = P.load_manifest(Path(plan["manifest"]), plan["manifest_file_sha256"])
    prompts.extend(P.sensitivity_prompts())
    sha = P.validate_manifest(prompts, full=True)
    need(sha == plan["manifest_sha256"] and len(prompts) == 2354, f"manifest mismatch ({len(prompts)})")
    bank = load_banked(P, json.loads(Path(args.banked).read_text()), prompts)
    base = f"http://127.0.0.1:{args.port}"
    need(json.loads(OPENER.open(f"{base}/health", timeout=10).read()).get("status") == "ok",
         "server unhealthy")
    encoder = RealEncoder(plan["snapshots"]["BF16"]["directory"]) if args.mode == "tokens" else None
    out = run_eval(base, args, P, prompts, encoder, bank, calib,
                   lambda: rocm_vram_gib(args.device_pci))
    verdict = finish(args, P, out, prompts, sha)
    return 0 if verdict == "GO" else 2


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except Halt as exc:
        print(f"HALT: {exc}", file=sys.stderr)
        sys.exit(3)
