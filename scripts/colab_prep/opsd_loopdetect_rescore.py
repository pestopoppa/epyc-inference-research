"""Offline CPU rescorer: terminal-loop rate + lexicon telemetry over archived SDPO traces."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opsd_diagnostics import detect_terminal_loop, lexicon_frequency, text_tokens  # noqa: E402

SCHEMA = "opsd_loopdetect_rescore_receipt/v1"
REQUIRED = ("schema", "task", "sources", "per_arm", "missing_fields", "detector")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rescore_trace_dir(root: Path) -> dict:
    arms, sources = {}, []
    for arm_dir in sorted(p for p in (root / "traces").iterdir() if p.is_dir()):
        n = loops = trunc = 0
        toks = 0
        counts = {}
        for f in sorted(arm_dir.glob("*.json.gz")):
            sources.append({"path": str(f), "sha256": sha256(f)})
            for key, gens in json.load(gzip.open(f)).items():
                for g in gens:
                    t = text_tokens(g.get("text", ""))
                    n += 1
                    toks += len(t)
                    trunc += bool(g.get("truncated"))
                    # archived generations end at EOS or truncation -> sequence end counts.
                    loops += detect_terminal_loop(t, True)["terminal_loop"]
                    for c, v in lexicon_frequency(g.get("text", ""))["counts"].items():
                        counts[c] = counts.get(c, 0) + v
        arms[arm_dir.name] = {"generations": n, "terminal_loops": loops,
                              "terminal_loop_rate": loops / n if n else None, "truncated": trunc,
                              "regex_tokens": toks,
                              "lexicon_per_1k_tokens": {c: 1000 * v / toks if toks else 0.0
                                                        for c, v in counts.items()}}
    return {"arms": arms, "sources": sources}


def validate_receipt(r: dict) -> list[str]:
    errs = [f"missing:{k}" for k in REQUIRED if k not in r]
    if r.get("schema") != SCHEMA:
        errs.append("bad schema")
    for s in r.get("sources", []):
        if len(s.get("sha256", "")) != 64:
            errs.append(f"bad sha {s.get('path')}")
    for a, v in r.get("per_arm", {}).items():
        if not 0 <= v["terminal_loops"] <= v["generations"]:
            errs.append(f"bad counts {a}")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", type=Path,
                    default=Path("/mnt/raid0/llm/artifacts/premiselift_sdpo_qwen3_4b_v1"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = rescore_trace_dir(a.artifact_root)
    receipt = {
        "schema": SCHEMA, "task": "COLAB-OPSD-LOOPDETECT-AND-NONSENSE-PREP-1",
        "detector": {"source": "arXiv:2609.38995 Table 2", "periods": [2, 50], "min_periods": 3,
                     "min_tokens": 30, "tokenization": "regex \\w+|[^\\w\\s] (text only; no token ids archived)"},
        "sources": res["sources"], "per_arm": res["arms"],
        "missing_fields": ["token_ids", "token_logprobs", "teacher_logprobs",
                           "K0/trigger_rate/G_sup/top20_entropy_share (need per-position student+teacher "
                           "distributions; archived summaries/traces hold text only)"],
        "other_scanned_no_rollouts": ["data/s4-colab-stablereinforce-tam-vs-sdpo-1",
                                      "data/s4-colab-autoclimb-sdpo-rubric-rl-1", "data/colab-receipts",
                                      "artifacts/{stablereinforce_tam_vs_sdpo_v1,autoclimb_sdpo_rubric_rl_v1,sdpo_lora_stack_27b_v1}"],
    }
    errs = validate_receipt(receipt)
    if errs:
        raise SystemExit(errs)
    a.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({arm: v["terminal_loop_rate"] for arm, v in res["arms"].items()}))


if __name__ == "__main__":
    main()
