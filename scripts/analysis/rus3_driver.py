#!/usr/bin/env python3
"""RUS-3 capture driver: K>=4 sampling, certified atomic writer + cleanup, rus2 probe arm, stop rules.

Wraps `rus3_within_question_sampler` (record building / scoring) and `rus2_trace_length_probe`.
Fixes the r4 smoke failure (result writer / cleanup not certified) and the r3 31/40 truncation
defect (n_predict floor MIN_N_PREDICT; default DEFAULT_N_PREDICT).

Modes (mutually exclusive):
  --dry-run    plan only, zero network, zero inference
  --fixture P  offline run on a JSONL fixture of records (or `__synthetic__`) through the full
               stop-rule / writer / probe pipeline; never touches HTTP
  --execute    live HTTP; refused (exit 3) unless WINDOW_CONFIRMED=1

Stop rule (checked after each question finishes): STOP_SUCCESS when >=8 of the 10 questions are
"computable" (>=K untruncated samples AND at least one pass and one fail among them);
STOP_FUTILE when computable + remaining questions < 8.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import datetime as dt
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

import rus3_within_question_sampler as s3  # noqa: E402

MIN_N_PREDICT = 8192  # r3 truncated 31/40; below this the driver refuses to run
DEFAULT_N_PREDICT = 16384
K_MIN = 4
REQUIRED_COMPUTABLE = 8
RUS2_SCRIPT = _DIR / "rus2_trace_length_probe.py"
WORK_PREFIX = ".rus3-work-"

SampleFn = Callable[[Mapping[str, Any], int], dict[str, Any]]


# ── config guards ────────────────────────────────────────────────────────────
def validate_config(k: int, temperature: float, n_predict: int) -> None:
    if k < K_MIN:
        raise ValueError(f"K must be >= {K_MIN}, got {k}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if n_predict < MIN_N_PREDICT:
        raise ValueError(
            f"n_predict {n_predict} < {MIN_N_PREDICT}: would reproduce the r3 31/40 truncation defect"
        )


# ── certified atomic writer + cleanup ────────────────────────────────────────
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> dict[str, Any]:
    """tmp file in the same dir -> fsync -> os.replace -> read-back sha verify. Returns a certificate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    want = hashlib.sha256(data).hexdigest()
    got = sha256_file(path)
    if got != want:
        raise OSError(f"atomic write verify failed for {path}: {got} != {want}")
    return {"path": str(path), "bytes": len(data), "sha256": got, "verified": True}


def atomic_write_json(path: Path, obj: Any) -> dict[str, Any]:
    return atomic_write_bytes(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    body = "".join(json.dumps(dict(r), ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    return atomic_write_bytes(path, body.encode("utf-8"))


def leftover_artifacts(out_dir: Path) -> list[str]:
    if not out_dir.exists():
        return []
    return sorted(p.name for p in out_dir.iterdir() if p.name.endswith(".tmp") or p.name.startswith(WORK_PREFIX))


@contextlib.contextmanager
def workdir(out_dir: Path):
    """Scratch dir inside out_dir; always removed, even on exception."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wd = Path(tempfile.mkdtemp(prefix=WORK_PREFIX, dir=out_dir))
    try:
        yield wd
    finally:
        shutil.rmtree(wd, ignore_errors=True)


def cleanup_certificate(out_dir: Path) -> dict[str, Any]:
    left = leftover_artifacts(out_dir)
    return {"certified_clean": not left, "leftover": left}


# ── stop rules ───────────────────────────────────────────────────────────────
def question_state(records: Sequence[Mapping[str, Any]], k: int = K_MIN) -> dict[str, Any]:
    unt = [r for r in records if not s3.is_record_truncated(r) and int(r.get("tokens_generated") or 0) > 0]
    passes = sum(1 for r in unt if r["passed"])
    return {
        "untruncated": len(unt),
        "computable": len(unt) >= k and 0 < passes < len(unt),
    }


def decide_stop(states: Mapping[str, Mapping[str, Any]], total_questions: int,
                required: int = REQUIRED_COMPUTABLE) -> str:
    computable = sum(1 for s in states.values() if s["computable"])
    remaining = total_questions - len(states)
    if computable >= required:
        return "STOP_SUCCESS"
    if computable + remaining < required:
        return "STOP_FUTILE"
    return "CONTINUE"


def collect(questions: Sequence[Mapping[str, Any]], sample_fn: SampleFn, k: int,
            max_factor: int = 2, required: int = REQUIRED_COMPUTABLE) -> tuple[list[dict], dict]:
    """Sample question by question; per question draw until k untruncated or k*max_factor draws."""
    records: list[dict] = []
    states: dict[str, dict] = {}
    verdict = "CONTINUE"
    for q in questions:
        qid = str(q["question_id"])
        qrecs: list[dict] = []
        idx = 0
        while idx < k * max_factor and question_state(qrecs, k)["untruncated"] < k:
            try:
                qrecs.append(sample_fn(q, idx))
            except IndexError:  # offline fixture has no more draws
                break
            idx += 1
        records.extend(qrecs)
        states[qid] = question_state(qrecs, k)
        verdict = decide_stop(states, len(questions), required)
        if verdict != "CONTINUE":
            break
    if verdict == "CONTINUE":
        verdict = "STOP_FUTILE"  # exhausted questions below the requirement
    return records, {"verdict": verdict, "questions_run": len(states), "states": states,
                     "computable": sum(1 for s in states.values() if s["computable"])}


# ── rus2 probe arm ───────────────────────────────────────────────────────────
def run_rus2_probe(records: Sequence[Mapping[str, Any]], work: Path, role: str, suite: str) -> dict[str, Any]:
    """Convert untruncated records to the rus2 eval format and run rus2_trace_length_probe.py."""
    rdir = work / "rus2_results"
    (rdir / "eval").mkdir(parents=True, exist_ok=True)
    lines = []
    for r in records:
        if s3.is_record_truncated(r):
            continue
        lines.append(json.dumps({
            "suite": str(r["suite"]), "question_id": str(r["question_id"]),
            "timestamp": f"{r['question_id']}#{r['sample_idx']}",
            "role_results": {f"{r['role']}:direct": {
                "role": str(r["role"]), "tokens_generated": int(r["tokens_generated"]),
                "passed": bool(r["passed"]), "temperature": r["temperature"],
                "answer": r.get("reasoning_trace") or ""}}}))
    (rdir / "eval" / "rus3.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = work / "rus2_out.json"
    proc = subprocess.run(
        [sys.executable, str(RUS2_SCRIPT), "--results-dir", str(rdir), "--out", str(out), "--min-questions", "1"],
        capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rus2 probe rc={proc.returncode}: {proc.stderr[-500:]}")
    res = json.loads(out.read_text(encoding="utf-8"))
    rows = [x for x in res["rows"] if x["role"] == role and x["suite"] == suite] or res["rows"]
    row = rows[0] if rows else {}
    return {"rc": 0, "row": row, "within_pooled_auroc": row.get("within_pooled_auroc"),
            "within_questions_mixed": row.get("within_questions_mixed", 0),
            "script_sha256": res.get("script_sha256")}


# ── orchestration ────────────────────────────────────────────────────────────
def live_sample_fn(base_url: str, model: str, role: str, suite: str, temperature: float,
                   n_predict: int, timeout: float) -> SampleFn:
    s3.require_window_confirmed()

    cache: dict[str, list[dict[str, Any]]] = {}

    def fn(q: Mapping[str, Any], idx: int) -> dict[str, Any]:
        qid = str(q["question_id"])
        while len(cache.setdefault(qid, [])) <= idx:  # fetch K-blocks lazily
            cache[qid].extend(s3.run_live_sampling(
                [q], base_url=base_url, model=model, role=role, suite=suite,
                k_samples=K_MIN, temperature=temperature, n_predict=n_predict, timeout=timeout))
        r = dict(cache[qid][idx])
        r["sample_idx"] = idx
        return r
    return fn


def fixture_sample_fn(records: Sequence[Mapping[str, Any]]) -> SampleFn:
    by_q: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by_q.setdefault(str(r["question_id"]), []).append(r)

    def fn(q: Mapping[str, Any], idx: int) -> dict[str, Any]:
        pool = by_q.get(str(q["question_id"]), [])
        if idx >= len(pool):
            raise IndexError("fixture exhausted")
        return dict(pool[idx])
    return fn


def run(questions: Sequence[Mapping[str, Any]], sample_fn: SampleFn, *, out_dir: Path, role: str, suite: str,
        k: int, temperature: float, n_predict: int, mode: str, tag: str = "rus3") -> dict[str, Any]:
    validate_config(k, temperature, n_predict)
    records, stop = collect(questions, sample_fn, k)
    with workdir(out_dir) as wd:
        probe = run_rus2_probe(records, wd, role, suite)
    summary = s3.score_records(records)
    result = {
        "instrument": "rus3_driver.v1", "mode": mode, "role": role, "suite": suite, "k": k,
        "temperature": temperature, "n_predict": n_predict, "stop": stop,
        "rus2_probe_arm": probe, "scoring": summary,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_sha256": sha256_file(Path(__file__)),
    }
    writes = [atomic_write_jsonl(out_dir / f"{tag}.samples.jsonl", records),
              atomic_write_json(out_dir / f"{tag}.result.json", result)]
    cert = cleanup_certificate(out_dir)
    result_cert = {"writes": writes, "cleanup": cert}
    atomic_write_json(out_dir / f"{tag}.certificate.json", result_cert)
    cert = cleanup_certificate(out_dir)
    result_cert["cleanup"] = cert
    result["certificate"] = result_cert
    if not cert["certified_clean"]:
        raise RuntimeError(f"cleanup not certified: {cert['leftover']}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--fixture", type=Path, nargs="?", const=Path("__synthetic__"))
    m.add_argument("--execute", action="store_true")
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--role", default="architect_general")
    ap.add_argument("--suite", default="math")
    ap.add_argument("-k", "--k-samples", type=int, default=K_MIN)
    ap.add_argument("--temperature", type=float, default=s3.DEFAULT_TEMPERATURE)
    ap.add_argument("--n-predict", type=int, default=DEFAULT_N_PREDICT)
    ap.add_argument("--base-url")
    ap.add_argument("--model", default="local")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out-dir", type=Path, default=Path("rus3-out"))
    a = ap.parse_args(argv)

    try:
        validate_config(a.k_samples, a.temperature, a.n_predict)
    except ValueError as exc:
        sys.stderr.write(f"config refused: {exc}\n")
        return 2
    synth_q = [{"question_id": f"q{i:02d}", "prompt": f"Synthetic question {i}"} for i in range(10)]
    questions = s3.load_questions(a.questions) if a.questions else synth_q

    if a.dry_run:
        plan = s3.build_sampling_plan(questions, role=a.role, suite=a.suite, k_samples=a.k_samples,
                                      temperature=a.temperature, n_predict=a.n_predict,
                                      base_url=a.base_url, model=a.model)
        plan.update({"driver": "rus3_driver.v1", "min_n_predict": MIN_N_PREDICT,
                     "stop_rule": f">={REQUIRED_COMPUTABLE} computable or futility", "network_calls": 0})
        print(json.dumps(plan, indent=2))
        return 0
    if a.fixture is not None:
        if str(a.fixture) == "__synthetic__":
            recs = s3.generate_synthetic_mock_records(role=a.role, suite=a.suite, n_questions=len(questions),
                                                      k_samples=a.k_samples, temperature=a.temperature)
            questions = [{"question_id": f"q{i:02d}", "prompt": ""} for i in range(len(questions))]
        else:
            recs, _ = s3.load_sample_records(a.fixture)
        result = run(questions, fixture_sample_fn(recs), out_dir=a.out_dir, role=a.role, suite=a.suite,
                     k=a.k_samples, temperature=a.temperature, n_predict=a.n_predict, mode="fixture")
    else:
        s3.require_window_confirmed()  # exit 3 path via SystemExit in the sampler
        if not (a.questions and a.base_url):
            sys.stderr.write("--questions and --base-url required with --execute\n")
            return 2
        fn = live_sample_fn(a.base_url, a.model, a.role, a.suite, a.temperature, a.n_predict, a.timeout)
        result = run(questions, fn, out_dir=a.out_dir, role=a.role, suite=a.suite, k=a.k_samples,
                     temperature=a.temperature, n_predict=a.n_predict, mode="live")
    print(json.dumps({"stop": result["stop"]["verdict"], "computable": result["stop"]["computable"],
                      "within_pooled_auroc": result["rus2_probe_arm"]["within_pooled_auroc"],
                      "cleanup": result["certificate"]["cleanup"]}, indent=2))
    return 0 if result["stop"]["verdict"] == "STOP_SUCCESS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
