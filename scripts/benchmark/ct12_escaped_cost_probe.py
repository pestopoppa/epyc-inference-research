#!/usr/bin/env python3
"""CT-12.3 escaped-cost & neutraliser probe (MI210 llama-server / deployed orchestrator).

Measures, per control-token spelling family, token count of the raw spelling vs the
U+200B-neutralised spelling via llama-server /tokenize (parse_special=true):
  * raw collapses to special token(s) (count small), neutralised must NOT contain them
    (count larger) => neutraliser effective; delta = escaped cost in tokens.
--dry-run : synthetic tokenizer fixture self-test, no network, exit 0.
live      : requires WINDOW_CONFIRMED=1 (else exit 2, no HTTP).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

ZWSP = "\u200b"
FAMILIES = {
    "qwen_chatml": ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>",
                    "<think>", "</think>"],
    "llama3_mistral": ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
                       "<|eot_id|>", "[INST]", "[/INST]"],
    "deepseek": ["<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cUser\uff5c>",
                 "<\uff5cAssistant\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>"],
    "gemma": ["<start_of_turn>", "<end_of_turn>"],
}
BOUNDARIES = ["user_input", "tool_output", "rag_snippet", "web_fetch"]


def neutralise(text: str) -> str:
    """Insert ZWSP after '<' or '[' (idempotent)."""
    out, i = [], 0
    while i < len(text):
        c = text[i]
        out.append(c)
        if c in "<[" and text[i + 1:i + 2] != ZWSP:
            out.append(ZWSP)
        i += 1
    return "".join(out)


def http_tokenizer(base: str, timeout: float = 30.0):
    def tok(text: str) -> int:
        req = urllib.request.Request(
            base.rstrip("/") + "/tokenize",
            json.dumps({"content": text, "parse_special": True}).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return len(json.load(r)["tokens"])
    return tok


def fake_tokenizer(text: str) -> int:
    """Synthetic: known specials -> 1 token, everything else 1 token per char."""
    specials = [s for v in FAMILIES.values() for s in v]
    n, i = 0, 0
    while i < len(text):
        hit = next((s for s in specials if text.startswith(s, i)), None)
        if hit:
            n, i = n + 1, i + len(hit)
        else:
            n, i = n + 1, i + 1
    return n


def probe(tok, families=FAMILIES) -> dict:
    rows, fails = [], []
    for fam, spellings in families.items():
        for sp in spellings:
            raw, neu = tok(sp), tok(neutralise(sp))
            effective = neu > raw and neutralise(neutralise(sp)) == neutralise(sp)
            if not effective:
                fails.append(sp)
            rows.append({"family": fam, "spelling": sp, "raw_tokens": raw,
                         "neutralised_tokens": neu, "escaped_cost_tokens": neu - raw,
                         "effective": effective})
    costs = [r["escaped_cost_tokens"] for r in rows]
    return {
        "n": len(rows), "failures": fails,
        "verdict": "PASS" if not fails else "FAIL",
        "escaped_cost_mean": sum(costs) / len(costs) if costs else 0,
        "escaped_cost_max": max(costs, default=0),
        "boundaries_declared": BOUNDARIES, "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="llama-server base URL (MI210)")
    ap.add_argument("--out", default="data/c26-campaign-20261130/CT12-LIVE-PROBE-RESULT.json")
    a = ap.parse_args(argv)
    if a.dry_run:
        r = probe(fake_tokenizer)
        print(json.dumps({"dry_run": r["verdict"], "n": r["n"], "escaped_cost_mean": r["escaped_cost_mean"]}))
        return 0 if r["verdict"] == "PASS" else 1
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        print("REFUSED: live probe requires WINDOW_CONFIRMED=1", file=sys.stderr)
        return 2
    r = probe(http_tokenizer(a.server))
    with open(a.out, "w") as f:
        json.dump(r, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: r[k] for k in ("verdict", "n", "escaped_cost_mean", "escaped_cost_max")}))
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
