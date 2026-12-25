#!/usr/bin/env python3
"""TD-17 frozen OOD calibration slice: champion-sidecar runner (native + JSON arms, 5 variants x 300 tickets).

  --dry-run : verify bundle SHA-256s, import src.typed_decisions, stub end-to-end score, PII + rounding checks (no model).
  --run     : live; needs WINDOW_CONFIRMED=1, --server-url ROLE=http://127.0.0.1:PORT, --reasoning off, --results, --out.
Exit codes: 0 complete, 75 partial (stop-file / resumable), 2 refusal / failed check, 3 preflight failure.
Reference temperatures (Jev, corrected) are report metadata only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = (
    HERE / "bundle"
    if (HERE / "bundle").exists()
    else Path("/mnt/raid0/llm/tmp/s2_td17_prep/bundle")
)
ORCH = os.environ.get("ORCH_ROOT", "/mnt/raid0/llm/tmp/s2_td16_run/orch_wt")
if ORCH not in sys.path:
    sys.path.insert(0, ORCH)

VARIANTS = ("known", "fresh_known", "tier_ablated", "priority_forced_choice", "priority_with_unknown")
ARMS = ("native", "json")
UNKNOWN_VARIANTS = ("priority_forced_choice", "priority_with_unknown")
UNKNOWN_LABEL = "unknown"
PII_RE = re.compile(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])")
JEV_REFERENCE = {"tag": "jev_reference_corrected_temperatures", "temperatures": [1.30, 1.92], "role": "report_metadata_only"}
ND = 6


def r6(x):
    """Round every float to 6 decimals (recursively); NaN/inf become None."""
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, ND)
    if isinstance(x, dict):
        return {k: r6(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r6(v) for v in x]
    return x


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


# ---------------------------------------------------------------- bundle
def verify_bundle(bundle: Path) -> dict:
    """Check manifest file hashes, variant set, 300 tickets/variant. Raises SystemExit on any mismatch."""
    man = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for fn, want in man["files"].items():
        p = bundle / fn
        if not p.exists() or sha256_file(p) != want:
            raise SystemExit(f"bundle sha256 mismatch: {fn}")
    for v in VARIANTS:
        if man["counts"].get(v) != 300 or f"{v}.jsonl" not in man["files"] or f"{v}.sealed-truth.jsonl" not in man["files"]:
            raise SystemExit(f"bundle variant {v} missing or count != 300")
    if sorted(man.get("required_arms", ())) != sorted(ARMS):
        raise SystemExit("manifest required_arms != native,json")
    return man


def load_variant(bundle: Path, v: str) -> tuple[list[dict], dict[str, dict]]:
    rows = read_jsonl(bundle / f"{v}.jsonl")
    truth = {t["fixture_id"]: t for t in read_jsonl(bundle / f"{v}.sealed-truth.jsonl")}
    if len(rows) != 300 or {r["fixture_id"] for r in rows} != set(truth):
        raise SystemExit(f"{v}: inputs/truth mismatch")
    return rows, truth


def build_questions(row: dict) -> list:
    from src.typed_decisions.jev_ood_calibration import _question_from_payload
    return [_question_from_payload(q, "bundle", 0) for q in row["questions"]]


# ---------------------------------------------------------------- reasoning-off preflight
def reasoning_preflight(url: str, post=None) -> dict:
    """First reply must carry no reasoning: chat-completion with enable_thinking=false; fail on <think> / reasoning_content."""
    body = {"messages": [{"role": "user", "content": "Reply with the single word: ok"}], "max_tokens": 24,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

    def default_post(u, b):
        req = urllib.request.Request(u.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    resp = (post or default_post)(url, body)
    msg = (resp.get("choices") or [{}])[0].get("message", {})
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    ok = bool(content.strip()) and not reasoning.strip() and "<think" not in content.lower()
    return {"reasoning": "off", "ok": ok, "reasoning_content_len": len(reasoning), "content_len": len(content)}


def server_model_path(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/props", timeout=15) as r:
            mp = json.loads(r.read()).get("model_path")
        return mp if isinstance(mp, str) and mp else None
    except Exception:
        return None


# ---------------------------------------------------------------- run + checkpoint
def read_units(path: Path, smoke: bool) -> dict[str, dict]:
    """Resume units; smoke units are quarantined from a live file (and live units ignored in smoke)."""
    units, keep, quar = {}, [], []
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            u = json.loads(line)
            if bool(u.get("smoke")) != smoke:
                if u.get("smoke"):
                    quar.append(line)
                    continue
                keep.append(line)
                continue
            keep.append(line)
            units[u["unit_id"]] = u
    if quar:
        path.with_name(path.name + f".smoke-{int(time.time())}.jsonl").write_text("\n".join(quar) + "\n")
        path.write_text("".join(x + "\n" for x in keep))
    return units


def _decision_record(d) -> dict:
    return {"qid": d.question_id, "kind": getattr(d.kind, "value", str(d.kind)), "value": d.value,
            "probs": {str(k): float(v) for k, v in dict(d.probabilities).items()},
            "confidence": None if d.confidence is None else float(d.confidence)}


def run_all(bundle: Path, results: Path, primitives, run_fn, role: str, smoke: bool, stop_file: str | None,
            variants=VARIANTS, arms=ARMS) -> str | None:
    units = read_units(results, smoke)
    results.parent.mkdir(parents=True, exist_ok=True)
    for v in variants:
        rows, _ = load_variant(bundle, v)
        if smoke:
            rows = rows[:4]
        for arm in arms:
            for row in rows:
                uid = f"{v}|{arm}|{row['fixture_id']}"
                if uid in units:
                    continue
                if stop_file and Path(stop_file).exists():
                    return "stop-file"
                res = run_fn(primitives, state=row["state"], questions=build_questions(row), role=role, mode=arm)
                u = {"unit_id": uid, "variant": v, "arm": arm, "fixture_id": row["fixture_id"], "pair_id": row["pair_id"],
                     "decisions": [_decision_record(d) for d in res.decisions],
                     "failures": [f"{f.reason}:{f.detail}" for f in res.failures][:5],
                     "prompt_sha256": getattr(res, "prompt_sha256", None)}
                if smoke:
                    u["smoke"] = True
                units[uid] = u
                with results.open("a") as f:
                    f.write(json.dumps(r6(u)) + "\n")
    return None


# ---------------------------------------------------------------- scoring
def _norm(v):
    return v if isinstance(v, (int, str)) and not isinstance(v, bool) else v


def _truth_for(qid: str, t: dict):
    lab = t["source_observed_labels"]
    if qid in lab:
        return lab[qid], True
    for k, val in lab.items():
        if qid.rsplit("-", 1)[-1] == k.rsplit("-", 1)[-1]:
            return val, True
    return None, False


def _conf(d: dict) -> float:
    if d.get("confidence") is not None:
        return float(d["confidence"])
    return max(d["probs"].values()) if d["probs"] else 0.0


def calib_rows(units: list[dict], truth: dict[str, dict]) -> list[dict]:
    out = []
    for u in units:
        t = truth[u["fixture_id"]]
        for d in u["decisions"]:
            want, ok = _truth_for(d["qid"], t)
            if not ok:
                continue
            out.append({"kind": d["kind"], "confidence": _conf(d), "correct": d["value"] == want, "cluster": u["pair_id"],
                        "question_id": d["qid"], "fixture_id": u["fixture_id"]})
    return out


def _basic(conf, y) -> dict:
    from src.typed_decisions.calibration_receipt import nll
    n = len(conf)
    if not n:
        return {"n": 0}
    return {"n": n, "accuracy": sum(y) / n, "mean_max_probability": sum(conf) / n,
            "brier": sum((c - o) ** 2 for c, o in zip(conf, y)) / n, "nll": nll(conf, y, floor=1e-6)}


def calibration_block(rows: list[dict], model_pin, seed: int, n_boot: int) -> dict:
    from src.typed_decisions.calibration_receipt import build_receipt_upgrade
    allrows = rows + [{**r, "kind": "all"} for r in rows]
    rec = build_receipt_upgrade(allrows, model_pin=model_pin, seed=seed, n_boot=n_boot)
    for kind, blk in rec["per_kind"].items():
        rs = [r for r in allrows if r["kind"] == kind]
        blk["basic"] = _basic([r["confidence"] for r in rs], [1.0 if r["correct"] else 0.0 for r in rs])
        oof = blk["temperature_oof"]
        blk["temperature_search_bound_flag"] = bool(oof["single"]["on_bound"]) or any(
            r["T_on_bound"] for r in blk["floor_clamp_sensitivity"])
        blk["group_disjoint_oof_checked"] = oof.get("oof") is not None
    return rec


def unknown_metrics(units: list[dict], truth: dict[str, dict], variant: str) -> dict:
    n = invalid = elig = abst = abst_tp = exp_abs = fc_err = fc_n = 0
    mass = 0.0
    for u in units:
        t = truth[u["fixture_id"]]
        n += 1
        ds = u["decisions"]
        if not ds:
            invalid += 1
            continue
        d = ds[0]
        val = d["value"]
        cands = t.get("candidate_eligible", [])
        if val not in d["probs"] and str(val) not in d["probs"] and not isinstance(val, str):
            invalid += 1
            continue
        elig += val in cands
        mass += sum(p for k, p in d["probs"].items() if k in cands)
        is_abs = val == UNKNOWN_LABEL
        want_abs = bool(t.get("unknown_expected")) if variant == "priority_with_unknown" else False
        abst += is_abs
        abst_tp += is_abs and want_abs
        exp_abs += want_abs
        if not is_abs:
            fc_n += 1
            fc_err += val != t.get("benchmark_source_observed_choice")
    valid = n - invalid
    return {"n": n, "invalid_responses": invalid,
            "forced_choice_error": fc_err / fc_n if fc_n else None, "forced_choice_n": fc_n,
            "abstain_rate": abst / valid if valid else None,
            "abstain_precision": abst_tp / abst if abst else None,
            "abstain_recall": abst_tp / exp_abs if exp_abs else None, "abstain_expected": exp_abs,
            "candidate_eligibility": elig / valid if valid else None,
            "probability_mass_over_eligible_candidates": mass / valid if valid else None}


def paired_native_vs_json(by: dict, seed: int, n_boot: int) -> dict | None:
    from src.typed_decisions.calibration_receipt import paired_clustered_bootstrap_diff
    a = {(r["fixture_id"], r["question_id"]): r for r in by.get("native", [])}
    b = {(r["fixture_id"], r["question_id"]): r for r in by.get("json", [])}
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    res = paired_clustered_bootstrap_diff([a[k]["confidence"] for k in keys], [b[k]["confidence"] for k in keys],
                                          [1.0 if a[k]["correct"] else 0.0 for k in keys], [a[k]["cluster"] for k in keys],
                                          n_boot=n_boot, seed=seed)
    res["definition"] = "ECE(native) - ECE(json), same rows, pair_id-clustered"
    return res


def score(bundle: Path, units: dict[str, dict], model_pin, seed=0, n_boot=500, variants=VARIANTS, arms=ARMS) -> dict:
    report: dict = {"variants": {}}
    for v in variants:
        _, truth = load_variant(bundle, v)
        by_rows: dict = {}
        vb: dict = {}
        for arm in arms:
            us = [u for u in units.values() if u["variant"] == v and u["arm"] == arm]
            rows = calib_rows(us, truth)
            by_rows[arm] = rows
            blk = {"tickets": len(us), "calibration": calibration_block(rows, model_pin, seed, n_boot) if rows else None}
            if v in UNKNOWN_VARIANTS:
                blk["unknown"] = unknown_metrics(us, truth, v)
            vb[arm] = blk
        vb["paired_native_vs_json"] = paired_native_vs_json(by_rows, seed, n_boot)
        report["variants"][v] = vb
    return report


def finalize(report: dict, meta: dict) -> dict:
    out = r6({**meta, **report, "jev_reference": JEV_REFERENCE})
    text = json.dumps(out)
    if PII_RE.search(text):
        raise SystemExit("PII regex hit in report (12-19 digit run)")
    return out


# ---------------------------------------------------------------- dry run
def stub_run_fn_simple(bundle: Path):
    """Truth lookup keyed by (variant-specific) first question id."""
    from src.typed_decisions.types import Decision
    tmap = {}
    for v in VARIANTS:
        rows, truth = load_variant(bundle, v)
        for r in rows:
            tmap[(r["fixture_id"])] = truth[r["fixture_id"]]
    by_state = {}
    for v in VARIANTS:
        for r in load_variant(bundle, v)[0]:
            by_state[(r["state"], r["questions"][0]["id"], len(r["questions"][0]["options"]))] = r["fixture_id"]

    def run_fn(primitives, *, state, questions, role, mode, **_):
        q0 = questions[0]
        fid = by_state[(state, q0.id, len(q0.options))]
        t = tmap[fid]
        h = int(hashlib.sha256(f"{fid}{mode}".encode()).hexdigest(), 16)
        decs = []
        for q in questions:
            labels = list(q.options) or list(q.levels) or [True, False]
            want, _ok = _truth_for(q.id, t)
            if q.id.endswith("priority-choice"):
                want = t.get("benchmark_source_observed_choice") or ("Low", "Normal", "High", "Critical")[t["clean_oracle_priority"]]
                if UNKNOWN_LABEL in labels and t.get("unknown_expected") and h % 3 == 0:
                    want = UNKNOWN_LABEL
            pick = want if (h % 5 and want in labels) else labels[(h >> 3) % len(labels)]
            conf = 0.6 + (h % 40) / 100 if mode == "native" else 1.0
            probs = {lab: (1 - conf) / max(len(labels) - 1, 1) for lab in labels}
            probs[pick] = conf
            decs.append(Decision(question_id=q.id, kind=q.kind, value=pick, probabilities=probs, confidence=conf, mode=mode))
        return SimpleNamespace(decisions=tuple(decs), failures=(), raw_text="", mode=mode, elapsed_ms=0.0, prompt_sha256="stub")

    return run_fn


def dry_run(bundle: Path) -> int:
    import tempfile
    man = verify_bundle(bundle)
    import src.typed_decisions.calibration_receipt  # noqa: F401
    import src.typed_decisions.runner  # noqa: F401
    with tempfile.TemporaryDirectory() as td:
        state = SimpleNamespace()
        fn = stub_run_fn_simple(bundle)
        res = Path(td) / "r.jsonl"
        run_all(bundle, res, state, fn, "worker_general", False, None)
        units = read_units(res, False)
        assert len(units) == 3000, len(units)
        rep = finalize(score(bundle, units, {"stub": True}, n_boot=100), {"schema": "td17.dryrun", "stub": True})
    text = json.dumps(rep)
    assert not PII_RE.search(text)
    assert all(len(m.group(0).split(".")[1]) <= ND for m in re.finditer(r"-?\d+\.\d+", text))
    miss = [v for v in VARIANTS if v not in rep["variants"]]
    assert not miss
    print(json.dumps({"dry_run": "ok", "bundle_files_verified": len(man["files"]), "units": len(units),
                      "pii_hits": 0, "float_decimals_max": ND, "jev_reference": JEV_REFERENCE["temperatures"]}))
    return 0


# ---------------------------------------------------------------- main
def main(argv=None, primitives=None, run_fn=None, preflight=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--server-url", action="append", default=[])
    ap.add_argument("--role", default="worker_general")
    ap.add_argument("--reasoning", default=None)
    ap.add_argument("--results")
    ap.add_argument("--out")
    ap.add_argument("--stop-file")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    bundle = Path(a.bundle)
    if a.dry_run:
        return dry_run(bundle)
    if a.reasoning != "off" or not (a.results and a.out):
        print("refusing: --run needs --reasoning off, --results and --out", file=sys.stderr)
        return 2
    verify_bundle(bundle)
    overrides = {}
    for spec in a.server_url:
        r, _, u = spec.partition("=")
        if not (r and u.startswith("http://127.0.0.1:")):
            print(f"refusing: --server-url must be ROLE=http://127.0.0.1:PORT, got {spec!r}", file=sys.stderr)
            return 2
        overrides[r] = u.rstrip("/")
    if a.role not in overrides:
        print(f"refusing: --server-url {a.role}=URL required", file=sys.stderr)
        return 2
    if primitives is None and os.environ.get("WINDOW_CONFIRMED") != "1":
        print("refusing: live mode runs inference. Set WINDOW_CONFIRMED=1 inside a granted window.", file=sys.stderr)
        return 2
    pf = (preflight or reasoning_preflight)(overrides[a.role])
    if not pf["ok"]:
        print(f"reasoning-off preflight FAILED: {pf}", file=sys.stderr)
        return 3
    live = primitives is None
    if primitives is None:
        from src.typed_decisions.measure import _live_primitives
        primitives = _live_primitives(overrides)
    if run_fn is None:
        from src.typed_decisions.runner import run_typed_decisions as run_fn
    stopped = run_all(bundle, Path(a.results), primitives, run_fn, a.role, a.smoke, a.stop_file)
    units = read_units(Path(a.results), a.smoke)
    pin = {"model_path": server_model_path(overrides[a.role]) if live else None, "role": a.role}
    per = 4 if a.smoke else 300
    complete = len(units) == len(VARIANTS) * len(ARMS) * per
    rep = finalize(score(bundle, units, pin, a.seed, a.n_boot),
                   {"schema": "typed_decisions.td17_ood_calib_report.v1", "complete": complete, "stopped": stopped,
                    "smoke": a.smoke, "preflight": pf, "model_pin": pin, "units": len(units)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({"complete": complete, "stopped": stopped, "units": len(units)}))
    return 0 if complete else 75


if __name__ == "__main__":
    sys.exit(main())
