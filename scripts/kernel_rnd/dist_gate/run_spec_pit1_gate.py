#!/usr/bin/env python3
"""Reusable SPEC-PIT.1 distribution-gate runner and offline replay evaluator.

Supports:
  * ``--dry-run``     -- validates points, prompts, request payloads, and gate self-tests without
                         touching any server or benchmark.
  * ``--replay-dir``  -- replays an existing ``results.jsonl`` run directory at full IEEE-754 float
                         precision through interim and final ``spec_dist_gate`` checks.
  * Live HTTP mode    -- runs ABBA blocks against running ``llama-server`` OFF/ON HTTP endpoints with
                         ``pit_probs=true`` and ``post_sampling_probs=true``, full-precision JSONL
                         checkpoints, interim OFF-arm out-of-support guard, and final gate verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from . import spec_dist_gate as G
else:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    import spec_dist_gate as G

CANONICAL_POINTS: Dict[str, Tuple[float, float]] = {
    "t1p100": (1.0, 1.0),
    "t1p095": (1.0, 0.95),
    "t4p095": (4.0, 0.95),
}

DEFAULT_N_TRAJECTORIES = 128
DEFAULT_N_TOKENS = 1024
DEFAULT_BLOCK_SIZE = 16
DEFAULT_INTERIM_TRAJECTORIES = 64
DEFAULT_BASE_SEED = 91000
DEFAULT_TOP_LOGPROBS = 20

BUILTIN_PROMPTS: List[Dict[str, str]] = [
    {"id": f"builtin-{i}", "prompt": text}
    for i, text in enumerate(
        (
            "Write a Python function to merge two sorted lists in linear time.",
            "Explain the difference between a mutex and a semaphore in systems programming.",
            "Implement binary search returning the leftmost insertion index in Python.",
            "Summarize how rotary positional embeddings encode relative token distance.",
            "Write a SQL query to find the second highest distinct salary in a table.",
            "Explain why floating-point addition is not associative with a concrete example.",
            "Implement an LRU cache using a doubly linked list and hash map in Python.",
            "Describe how speculative decoding preserves the target token distribution.",
            "Write a regular expression and Python helper to validate IPv4 addresses.",
            "Explain NUMA memory bandwidth effects on multi-socket CPU inference.",
            "Implement topological sort using Kahn's algorithm and detect cycles.",
            "Describe how top-p nucleus sampling truncates the candidate distribution.",
            "Write a Python function to compute the Levenshtein edit distance with O(min(m,n)) space.",
            "Explain why Kolmogorov-Smirnov tests on randomized PIT detect sampling bias.",
            "Write a concise Python parser for JSONL logs that skips truncated trailing lines.",
        )
    )
]


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def resolve_point(
    point: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    *,
    allow_custom: bool = False,
) -> Tuple[str, float, float]:
    """Resolve and validate a SPEC-PIT.1 ``(name, temperature, top_p)`` point."""
    if point is not None:
        if point not in CANONICAL_POINTS:
            raise ValueError(
                f"unknown point {point!r}; expected one of {sorted(CANONICAL_POINTS)}"
            )
        pt_t, pt_p = CANONICAL_POINTS[point]
        if temperature is not None and not math.isclose(temperature, pt_t, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"--temperature {temperature} conflicts with point {point} (T={pt_t})")
        if top_p is not None and not math.isclose(top_p, pt_p, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"--top-p {top_p} conflicts with point {point} (top_p={pt_p})")
        return point, pt_t, pt_p

    if temperature is None and top_p is None:
        return "t1p100", *CANONICAL_POINTS["t1p100"]

    t_val = 1.0 if temperature is None else float(temperature)
    p_val = 1.0 if top_p is None else float(top_p)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"temperature must be finite and > 0 for SPEC-PIT.1, got {t_val!r}")
    if not math.isfinite(p_val) or not (0.0 < p_val <= 1.0):
        raise ValueError(f"top_p must be finite in (0, 1], got {p_val!r}")

    for name, (ct, cp) in CANONICAL_POINTS.items():
        if math.isclose(t_val, ct, rel_tol=0.0, abs_tol=1e-9) and math.isclose(
            p_val, cp, rel_tol=0.0, abs_tol=1e-9
        ):
            return name, ct, cp

    if not allow_custom:
        raise ValueError(
            f"(T={t_val}, top_p={p_val}) is not one of the 3 canonical SPEC-PIT.1 points "
            f"{list(CANONICAL_POINTS.values())}; pass --allow-custom-point to override"
        )
    return f"custom_t{t_val:g}_p{p_val:g}", t_val, p_val


def resolve_points(
    point: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    *,
    allow_custom: bool = False,
) -> List[Tuple[str, float, float]]:
    """Resolve either a single point or ``point='all'`` into a list of ``(name, T, top_p)``."""
    if point == "all":
        if temperature is not None or top_p is not None:
            raise ValueError("--temperature and --top-p cannot be combined with --point all")
        return [(name, t, p) for name, (t, p) in CANONICAL_POINTS.items()]
    return [resolve_point(point, temperature, top_p, allow_custom=allow_custom)]


def load_prompts(prompts_path: Optional[Path]) -> Tuple[List[Dict[str, str]], str]:
    """Load prompts from JSON (CAFE-1 dict or list) or fall back to built-in prompts."""
    if prompts_path is None:
        return list(BUILTIN_PROMPTS), "builtin"
    raw = json.loads(prompts_path.read_text(encoding="utf-8"))
    items = raw["prompts"] if isinstance(raw, dict) and "prompts" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"prompts file {prompts_path} contains no prompts")
    out: List[Dict[str, str]] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            out.append({"id": f"prompt-{idx}", "prompt": item})
        elif isinstance(item, Mapping) and isinstance(item.get("prompt"), str):
            out.append({"id": str(item.get("id", f"prompt-{idx}")), "prompt": item["prompt"]})
        else:
            raise ValueError(f"invalid prompt entry at index {idx} in {prompts_path}")
    return out, str(prompts_path)


def write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    """Atomically write JSON with flush + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def append_jsonl_record(path: Path, entry: Mapping[str, Any]) -> None:
    """Append one JSONL record at full IEEE-754 float precision and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def parse_completion_tokens(
    tokens: Sequence[Mapping[str, Any]],
    *,
    rank_cap: int = G.THRESHOLDS["rank_cap"],
) -> Tuple[List[List[Any]], int]:
    """Extract ``[pit_less, pit_tie, rank, prob]`` at full IEEE-754 float64 precision.

    Never rounds ``pit_less``, ``pit_tie``, or ``prob``.
    Returns ``(records, missing_pit_count)``.
    """
    recs: List[List[Any]] = []
    missing = 0
    for tok in tokens:
        if "pit_less" not in tok or "pit_tie" not in tok:
            missing += 1
            continue
        less_raw, tie_raw = tok["pit_less"], tok["pit_tie"]
        if less_raw is None or tie_raw is None:
            missing += 1
            continue
        top_entries = tok.get("top_probs") or tok.get("top_logprobs") or []
        tok_id = tok.get("id")
        ids = [entry.get("id") for entry in top_entries if isinstance(entry, Mapping)]
        rank = ids.index(tok_id) if tok_id is not None and tok_id in ids else rank_cap
        prob_raw = tok.get("prob")
        prob_val = None if prob_raw is None else float(prob_raw)
        recs.append([float(less_raw), float(tie_raw), min(rank, rank_cap), prob_val])
    return recs, missing


def raw_record_to_gate_record(raw: Any) -> Dict[str, Any]:
    """Convert a JSONL token record (list or dict) to a ``spec_dist_gate`` record dict."""
    if isinstance(raw, Mapping):
        rec: Dict[str, Any] = {
            "pit_less": float(raw["pit_less"]),
            "pit_tie": float(raw["pit_tie"]),
            "rank": int(raw.get("rank", G.THRESHOLDS["rank_cap"])),
        }
        if raw.get("prob") is not None:
            rec["prob"] = float(raw["prob"])
        if raw.get("is_out_of_support") is not None:
            rec["is_out_of_support"] = bool(raw["is_out_of_support"])
        if "key" in raw:
            rec["key"] = raw["key"]
        return rec
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        rec = {
            "pit_less": float(raw[0]),
            "pit_tie": float(raw[1]),
            "rank": int(raw[2]),
        }
        if len(raw) >= 4 and raw[3] is not None:
            rec["prob"] = float(raw[3])
        return rec
    raise ValueError(f"unsupported token record shape: {raw!r}")


def load_done_trajectories(results_jsonl: Path) -> Dict[str, Dict[str, Any]]:
    """Load completed ``DONE`` trajectories from JSONL, ignoring truncated trailing lines."""
    done: Dict[str, Dict[str, Any]] = {}
    if not results_jsonl.is_file():
        return done
    with results_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get("status") != "DONE":
                continue
            unit_id = str(row.get("unit_id") or f"{row.get('arm')}-{row.get('traj')}")
            done[unit_id] = row
    return done


def trajectories_to_requests(
    done: Mapping[str, Mapping[str, Any]],
    arm: str,
    *,
    limit: Optional[int] = None,
) -> List[List[Dict[str, Any]]]:
    """Convert stored trajectories for ``arm`` into sorted gate request lists."""
    units = sorted(
        (u for u in done.values() if u.get("arm") == arm),
        key=lambda u: int(u.get("traj", 0)),
    )
    if limit is not None:
        units = units[:limit]
    return [[raw_record_to_gate_record(r) for r in u.get("recs", ())] for u in units]


def summarize_arms(done: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute per-arm trajectory, throughput, draft-acceptance, and tail-support summaries."""
    summary: Dict[str, Dict[str, Any]] = {}
    for arm in ("OFF", "ON"):
        units = [u for u in done.values() if u.get("arm") == arm]
        pred_n = sum(int(u.get("predicted_n") or len(u.get("recs") or ())) for u in units)
        pred_ms = sum(float(u.get("predicted_ms") or 0.0) for u in units)
        tail_count = 0
        for u in units:
            for raw in u.get("recs") or ():
                if G.is_tail_support(raw_record_to_gate_record(raw)):
                    tail_count += 1
        summary[arm] = {
            "trajectories": len(units),
            "tokens": pred_n,
            "tok_s": round(pred_n / pred_ms * 1000.0, 3) if pred_ms > 0.0 else None,
            "draft_n": sum(int(u.get("draft_n") or 0) for u in units),
            "draft_accepted": sum(int(u.get("draft_n_accepted") or 0) for u in units),
            "tail_support_tokens": tail_count,
        }
    return summary


def build_chat_request_payload(
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    top_k: int = 0,
    min_p: float = 0.0,
    top_logprobs: int = DEFAULT_TOP_LOGPROBS,
) -> Dict[str, Any]:
    """Build a llama-server ``/v1/chat/completions`` request payload requesting PIT fields."""
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "min_p": min_p,
        "seed": seed,
        "ignore_eos": True,
        "cache_prompt": False,
        "stream": False,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "post_sampling_probs": True,
        "pit_probs": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def check_server_health(base_url: str, *, timeout_s: float = 5.0) -> Tuple[bool, str]:
    """Probe ``<base_url>/health`` without spawning or mutating any server process."""
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return 200 <= resp.status < 300, body[:200]
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, str(exc)[:200]


def request_trajectory(
    base_url: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    timeout_s: float = 7200.0,
) -> Dict[str, Any]:
    """Execute one HTTP ``/v1/chat/completions`` request and extract full-precision PIT records."""
    payload = build_chat_request_payload(
        prompt,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 3)
    timings = body.get("timings") or {}
    choices = body.get("choices") or [{}]
    toks = ((choices[0].get("logprobs") or {}).get("content")) or []
    recs, missing = parse_completion_tokens(toks)
    return {
        "wall_s": wall_s,
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "n_tok_records": len(toks),
        "missing_pit": missing,
        "recs": recs,
    }


def _gate_thresholds(
    *,
    min_tokens: Optional[int] = None,
    min_requests: Optional[int] = None,
    n_perm: Optional[int] = None,
) -> Dict[str, Any]:
    th = dict(G.THRESHOLDS)
    if min_tokens is not None:
        th["min_tokens"] = int(min_tokens)
    if min_requests is not None:
        th["min_requests"] = int(min_requests)
    if n_perm is not None:
        th["n_perm"] = int(n_perm)
    return th


def self_check() -> Dict[str, Any]:
    """Run deterministic in-memory checks covering precision, tail support, OOS, and OFF guard."""
    rng = random.Random(17)
    base_reqs = [
        [{"pit_less": rng.random(), "pit_tie": 1e-12, "rank": 0, "prob": 1e-12} for _ in range(250)]
        for _ in range(8)
    ]
    # Preserve full float64 precision through JSON round-trip.
    roundtripped = json.loads(json.dumps(base_reqs[0][0]))
    precision_ok = roundtripped["pit_tie"] == 1e-12

    pass_res = G.gate(base_reqs, base_reqs, thresholds={"n_perm": 200})

    tail_reqs = [[dict(r) for r in q] for q in base_reqs]
    tail_reqs[0][0] = {"pit_less": 3.485e-5, "pit_tie": 0.0, "rank": 20}
    tail_res = G.gate(tail_reqs, base_reqs, thresholds={"n_perm": 200})

    on_oos_reqs = [[dict(r) for r in q] for q in base_reqs]
    on_oos_reqs[0][0] = {"pit_less": 0.0, "pit_tie": 0.0, "rank": 20, "prob": 0.0}
    on_oos_res = G.gate(on_oos_reqs, base_reqs, thresholds={"n_perm": 200})

    off_oos_reqs = [[dict(r) for r in q] for q in base_reqs]
    off_oos_reqs[0][0] = {"pit_less": -1.0, "pit_tie": -1.0, "rank": 20}
    off_guard_final = G.gate(on_oos_reqs, off_oos_reqs, thresholds={"n_perm": 200})
    off_guard_interim = G.interim_gate(on_oos_reqs, off_oos_reqs)

    checks = {
        "precision_1e12_roundtrip": precision_ok,
        "tiny_tie_passes": pass_res["verdict"] == "PASS",
        "tail_support_passes": tail_res["verdict"] == "PASS" and tail_res["tail_support"] == 1,
        "genuine_oos_fails": on_oos_res["verdict"] == "FAIL" and on_oos_res["out_of_support"] == 1,
        "off_arm_guard_final_inconclusive": (
            off_guard_final["verdict"] == "INCONCLUSIVE"
            and off_guard_final.get("inconclusive_reason") == "off_arm_out_of_support"
        ),
        "off_arm_guard_interim_inconclusive": (
            off_guard_interim["verdict"] == "INCONCLUSIVE"
            and off_guard_interim.get("reason") == "off_arm_out_of_support"
        ),
    }
    return {"ok": all(checks.values()), "checks": checks}


def _find_replay_jsonl(replay_dir: Path) -> Path:
    for candidate in (replay_dir / "results.jsonl", replay_dir / "out" / "results.jsonl"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no results.jsonl found under {replay_dir} or {replay_dir / 'out'}")


def _load_replay_point(
    replay_dir: Path,
    point: Optional[str],
    temperature: Optional[float],
    top_p: Optional[float],
    *,
    allow_custom_point: bool,
) -> Tuple[str, float, float]:
    point_json = replay_dir / "point.json"
    if point is None and temperature is None and top_p is None and point_json.is_file():
        data = json.loads(point_json.read_text(encoding="utf-8"))
        return resolve_point(
            None,
            float(data["T"]),
            float(data["top_p"]),
            allow_custom=allow_custom_point,
        )
    return resolve_point(point, temperature, top_p, allow_custom=allow_custom_point)


def evaluate_replay_dir(
    replay_dir: Path,
    *,
    point: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    allow_custom_point: bool = False,
    interim_trajectories: int = DEFAULT_INTERIM_TRAJECTORIES,
    min_tokens: Optional[int] = None,
    min_requests: Optional[int] = None,
    n_perm: Optional[int] = None,
    seed: int = 12345,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Replay an existing run directory through interim and final SPEC-PIT.1 gates."""
    pt_name, t_val, p_val = _load_replay_point(
        replay_dir, point, temperature, top_p, allow_custom_point=allow_custom_point
    )
    jsonl_path = _find_replay_jsonl(replay_dir)
    done = load_done_trajectories(jsonl_path)
    th = _gate_thresholds(min_tokens=min_tokens, min_requests=min_requests, n_perm=n_perm)

    off_reqs = trajectories_to_requests(done, "OFF")
    on_reqs = trajectories_to_requests(done, "ON")
    interim: Optional[Dict[str, Any]] = None
    if len(on_reqs) >= interim_trajectories and len(off_reqs) >= interim_trajectories:
        interim = G.interim_gate(
            on_reqs[:interim_trajectories],
            ref=off_reqs[:interim_trajectories],
            thresholds=th,
            seed=seed,
        )

    final_gate = G.gate(on_reqs, ref=off_reqs, thresholds=th, seed=seed)
    off_alone = G.gate(off_reqs, thresholds=th, seed=seed + 1)
    report: Dict[str, Any] = {
        "mode": "replay",
        "at": utc_now(),
        "replay_dir": str(replay_dir),
        "results_jsonl": str(jsonl_path),
        "point": {"name": pt_name, "T": t_val, "top_p": p_val},
        "summary": summarize_arms(done),
        "interim": interim,
        "gate_on_vs_off": final_gate,
        "off_alone": {
            k: off_alone[k]
            for k in ("verdict", "ks_p", "ks_d", "n_tokens", "out_of_support", "tail_support")
        },
        "verdict": final_gate["verdict"],
    }
    if out_dir is not None:
        write_json_atomic(out_dir / "gate.json", report)
        write_json_atomic(
            out_dir / "RESULT.json",
            {
                "mode": "replay",
                "at": report["at"],
                "point": report["point"],
                "verdict": report["verdict"],
                "summary": report["summary"],
                "interim": interim,
                "gate_on_vs_off": final_gate,
                "off_alone": report["off_alone"],
            },
        )
    return report


def run_dry_run(
    *,
    point: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    allow_custom_point: bool = False,
    prompts_path: Optional[Path] = None,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_tokens: int = DEFAULT_N_TOKENS,
    block_size: int = DEFAULT_BLOCK_SIZE,
    interim_trajectories: int = DEFAULT_INTERIM_TRAJECTORIES,
    base_seed: int = DEFAULT_BASE_SEED,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate point(s), prompts, payload schema, and gate self-checks without inference."""
    points = resolve_points(point, temperature, top_p, allow_custom=allow_custom_point)
    prompts, prompts_source = load_prompts(prompts_path)
    selftest = self_check()
    sample_payloads = {
        name: build_chat_request_payload(
            prompts[0]["prompt"],
            temperature=t_val,
            top_p=p_val,
            max_tokens=n_tokens,
            seed=base_seed,
        )
        for name, t_val, p_val in points
    }
    plan = {
        "mode": "dry_run",
        "at": utc_now(),
        "ok": selftest["ok"],
        "selftest": selftest,
        "points": [{"name": n, "T": t, "top_p": p} for n, t, p in points],
        "prompts_count": len(prompts),
        "prompts_source": prompts_source,
        "schedule": {
            "n_trajectories_per_arm": n_trajectories,
            "n_tokens_per_trajectory": n_tokens,
            "block_size": block_size,
            "interim_trajectories": interim_trajectories,
            "base_seed": base_seed,
            "visit_order": "ABBA",
        },
        "out_dir": str(out_dir) if out_dir is not None else None,
        "sample_payloads": sample_payloads,
    }
    if not selftest["ok"]:
        raise RuntimeError(f"SPEC-PIT.1 self_check failed: {selftest}")
    return plan


def run_live_http(
    *,
    off_url: str,
    on_url: str,
    out_dir: Path,
    point: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    allow_custom_point: bool = False,
    prompts_path: Optional[Path] = None,
    n_trajectories: int = DEFAULT_N_TRAJECTORIES,
    n_tokens: int = DEFAULT_N_TOKENS,
    block_size: int = DEFAULT_BLOCK_SIZE,
    interim_trajectories: int = DEFAULT_INTERIM_TRAJECTORIES,
    base_seed: int = DEFAULT_BASE_SEED,
    min_tokens: Optional[int] = None,
    min_requests: Optional[int] = None,
    n_perm: Optional[int] = None,
    seed: int = 12345,
    request_timeout_s: float = 7200.0,
) -> Dict[str, Any]:
    """Execute SPEC-PIT.1 ABBA trajectories over HTTP against running OFF and ON servers."""
    if n_trajectories <= 0 or n_tokens <= 0 or block_size <= 0:
        raise ValueError("n_trajectories, n_tokens, and block_size must be positive")
    pt_name, t_val, p_val = resolve_point(
        point, temperature, top_p, allow_custom=allow_custom_point
    )
    prompts, prompts_source = load_prompts(prompts_path)
    selftest = self_check()
    if not selftest["ok"]:
        raise RuntimeError(f"SPEC-PIT.1 self_check failed: {selftest}")

    for arm_name, url in (("OFF", off_url), ("ON", on_url)):
        healthy, msg = check_server_health(url)
        if not healthy:
            result = {
                "mode": "live_http",
                "at": utc_now(),
                "point": {"name": pt_name, "T": t_val, "top_p": p_val},
                "verdict": "FUTILITY_HARNESS_SERVER",
                "reason": f"{arm_name} health check failed: {msg}",
            }
            write_json_atomic(out_dir / "RESULT.json", result)
            return result

    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    done = load_done_trajectories(results_jsonl)
    th = _gate_thresholds(min_tokens=min_tokens, min_requests=min_requests, n_perm=n_perm)
    arm_urls = {"OFF": off_url, "ON": on_url}
    looked = False

    n_blocks = (n_trajectories + block_size - 1) // block_size
    for block_idx in range(n_blocks):
        start = block_idx * block_size
        end = min(n_trajectories, start + block_size)
        idxs = list(range(start, end))
        arm_order = ("OFF", "ON") if block_idx % 2 == 0 else ("ON", "OFF")
        for arm in arm_order:
            for traj_idx in idxs:
                unit_id = f"{arm}-{traj_idx}"
                if unit_id in done:
                    continue
                p_item = prompts[traj_idx % len(prompts)]
                try:
                    resp = request_trajectory(
                        arm_urls[arm],
                        p_item["prompt"],
                        temperature=t_val,
                        top_p=p_val,
                        max_tokens=n_tokens,
                        seed=base_seed + traj_idx,
                        timeout_s=request_timeout_s,
                    )
                except Exception as exc:  # noqa: BLE001
                    result = {
                        "mode": "live_http",
                        "at": utc_now(),
                        "point": {"name": pt_name, "T": t_val, "top_p": p_val},
                        "verdict": "FUTILITY_HARNESS_SERVER",
                        "reason": f"{unit_id} request failed: {str(exc)[:300]}",
                        "summary": summarize_arms(done),
                    }
                    write_json_atomic(out_dir / "RESULT.json", result)
                    return result

                if resp["missing_pit"] > 0:
                    result = {
                        "mode": "live_http",
                        "at": utc_now(),
                        "point": {"name": pt_name, "T": t_val, "top_p": p_val},
                        "verdict": "FUTILITY_HARNESS_FIELDS",
                        "reason": f"{unit_id} missing pit_less/pit_tie in {resp['missing_pit']} token(s)",
                        "summary": summarize_arms(done),
                    }
                    write_json_atomic(out_dir / "RESULT.json", result)
                    return result

                if resp["predicted_n"] != n_tokens or len(resp["recs"]) != n_tokens:
                    result = {
                        "mode": "live_http",
                        "at": utc_now(),
                        "point": {"name": pt_name, "T": t_val, "top_p": p_val},
                        "verdict": "FUTILITY_HARNESS_SHORT_TRAJECTORY",
                        "reason": (
                            f"{unit_id} expected {n_tokens} tokens, got "
                            f"predicted_n={resp['predicted_n']} recs={len(resp['recs'])}"
                        ),
                        "summary": summarize_arms(done),
                    }
                    write_json_atomic(out_dir / "RESULT.json", result)
                    return result

                entry = {
                    "unit_id": unit_id,
                    "arm": arm,
                    "traj": traj_idx,
                    "prompt": p_item["id"],
                    "seed": base_seed + traj_idx,
                    "status": "DONE",
                    "at": utc_now(),
                    **resp,
                }
                append_jsonl_record(results_jsonl, entry)
                done[unit_id] = entry

        n_on = sum(1 for u in done.values() if u.get("arm") == "ON")
        n_off = sum(1 for u in done.values() if u.get("arm") == "OFF")
        if not looked and interim_trajectories > 0 and n_on >= interim_trajectories and n_off >= interim_trajectories:
            looked = True
            interim = G.interim_gate(
                trajectories_to_requests(done, "ON"),
                ref=trajectories_to_requests(done, "OFF"),
                thresholds=th,
                seed=seed,
            )
            interim_record = {"at": utc_now(), "n_on": n_on, "n_off": n_off, **interim}
            write_json_atomic(out_dir / "interim.json", interim_record)
            if interim["verdict"] in ("INCONCLUSIVE", "FAIL"):
                result = {
                    "mode": "live_http",
                    "at": utc_now(),
                    "point": {"name": pt_name, "T": t_val, "top_p": p_val},
                    "prompts_source": prompts_source,
                    "verdict": interim["verdict"],
                    "reason": (
                        interim["reason"]
                        if interim["verdict"] == "INCONCLUSIVE"
                        else "INTERIM_FUTILITY"
                    ),
                    "interim": interim_record,
                    "summary": summarize_arms(done),
                }
                write_json_atomic(out_dir / "RESULT.json", result)
                return result

    on_reqs = trajectories_to_requests(done, "ON")
    off_reqs = trajectories_to_requests(done, "OFF")
    final_gate = G.gate(on_reqs, ref=off_reqs, thresholds=th, seed=seed)
    off_alone = G.gate(off_reqs, thresholds=th, seed=seed + 1)
    gate_report = {
        "mode": "live_http",
        "at": utc_now(),
        "point": {"name": pt_name, "T": t_val, "top_p": p_val},
        "prompts_source": prompts_source,
        "summary": summarize_arms(done),
        "gate_on_vs_off": final_gate,
        "off_alone": {
            k: off_alone[k]
            for k in ("verdict", "ks_p", "ks_d", "n_tokens", "out_of_support", "tail_support")
        },
        "verdict": final_gate["verdict"],
    }
    write_json_atomic(out_dir / "gate.json", gate_report)
    write_json_atomic(out_dir / "RESULT.json", gate_report)
    return gate_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SPEC-PIT.1 distribution-gate runner and full-precision replay harness."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate points, prompts, payloads, and gate self-checks without inference.",
    )
    mode.add_argument(
        "--replay-dir",
        type=Path,
        help="Replay an existing SPEC-PIT.1 run directory (results.jsonl) without a server.",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run live ABBA trajectories against running OFF and ON llama-server HTTP endpoints.",
    )

    parser.add_argument(
        "--point",
        choices=[*sorted(CANONICAL_POINTS), "all"],
        default=None,
        help="Canonical (T, top_p) point: t1p100=(1.0,1.0), t1p095=(1.0,0.95), t4p095=(4.0,0.95), or all (dry-run).",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature T > 0.")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus top_p in (0, 1].")
    parser.add_argument(
        "--allow-custom-point",
        action="store_true",
        help="Allow (T, top_p) outside the 3 canonical SPEC-PIT.1 points.",
    )
    parser.add_argument("--prompts", type=Path, default=None, help="Path to prompts JSON file.")
    parser.add_argument("--off-url", type=str, default=None, help="Speculation-off reference server URL.")
    parser.add_argument("--on-url", type=str, default=None, help="Speculation-on candidate server URL.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for JSONL checkpoints, interim.json, gate.json, and RESULT.json.",
    )
    parser.add_argument("--n-trajectories", type=int, default=DEFAULT_N_TRAJECTORIES)
    parser.add_argument("--n-tokens", type=int, default=DEFAULT_N_TOKENS)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--interim-trajectories", type=int, default=DEFAULT_INTERIM_TRAJECTORIES)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--min-tokens", type=int, default=None)
    parser.add_argument("--min-requests", type=int, default=None)
    parser.add_argument("--n-perm", type=int, default=None)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--request-timeout-s", type=float, default=7200.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        out = run_dry_run(
            point=args.point,
            temperature=args.temperature,
            top_p=args.top_p,
            allow_custom_point=args.allow_custom_point,
            prompts_path=args.prompts,
            n_trajectories=args.n_trajectories,
            n_tokens=args.n_tokens,
            block_size=args.block_size,
            interim_trajectories=args.interim_trajectories,
            base_seed=args.base_seed,
            out_dir=args.out_dir,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.replay_dir is not None:
        if args.point == "all":
            parser.error("--point all is only valid with --dry-run")
        out = evaluate_replay_dir(
            args.replay_dir,
            point=args.point,
            temperature=args.temperature,
            top_p=args.top_p,
            allow_custom_point=args.allow_custom_point,
            interim_trajectories=args.interim_trajectories,
            min_tokens=args.min_tokens,
            min_requests=args.min_requests,
            n_perm=args.n_perm,
            seed=args.seed,
            out_dir=args.out_dir,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.point == "all":
        parser.error("--point all is only valid with --dry-run")
    if not args.off_url or not args.on_url:
        parser.error("--live requires both --off-url and --on-url")
    if args.out_dir is None:
        parser.error("--live requires --out-dir for JSONL checkpoints and RESULT.json")

    out = run_live_http(
        off_url=args.off_url,
        on_url=args.on_url,
        out_dir=args.out_dir,
        point=args.point,
        temperature=args.temperature,
        top_p=args.top_p,
        allow_custom_point=args.allow_custom_point,
        prompts_path=args.prompts,
        n_trajectories=args.n_trajectories,
        n_tokens=args.n_tokens,
        block_size=args.block_size,
        interim_trajectories=args.interim_trajectories,
        base_seed=args.base_seed,
        min_tokens=args.min_tokens,
        min_requests=args.min_requests,
        n_perm=args.n_perm,
        seed=args.seed,
        request_timeout_s=args.request_timeout_s,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
