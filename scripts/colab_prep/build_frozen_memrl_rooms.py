#!/usr/bin/env python3
"""Build frozen MemRL/SkillBank rooms (read-only sources) -> frozen_memrl_skillbank_rooms.json."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

DB = "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/strategies/strategies.db"
SKILL = "/mnt/raid0/llm/tmp/colab_results/wave4a_ev35_v3_qwen4_20261225/servelearn.skillbank.jsonl"
OUT = Path(__file__).resolve().parent / "frozen_memrl_skillbank_rooms.json"
SEED = 42

SYN = {"use": "employ", "always": "invariably", "avoid": "steer clear of", "increase": "raise",
       "reduce": "lower", "results": "outcomes", "model": "network", "prompt": "instruction",
       "improves": "boosts", "tasks": "jobs", "when": "whenever", "the": "the", "large": "big"}
ROUTES = [("route", "to the large model tier", "to the small model tier"),
          ("cache", "retrieved memory entries aggressively", "nothing from retrieval; always recompute"),
          ("escalate", "ambiguous requests to a human reviewer", "ambiguous requests never; answer directly"),
          ("apply", "the terse-answer prefix on every suite", "no terse-answer prefix on any suite")]


def load_strategies(db: str = DB) -> list[dict]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        val = {r[0]: r[1] / max(1, r[1] + r[2]) for r in con.execute(
            "select strategy_id,alpha,beta_fail from strategy_validity")}
        rows = con.execute("select id,description,insight,species from strategies order by id").fetchall()
    finally:
        con.close()
    out = []
    for sid, d, ins, sp in rows:
        txt = re.sub(r"\s+", " ", f"{d.strip()} :: {ins.strip()}").strip()
        if len(d) < 20 or len(ins) < 30:
            continue
        m = re.search(r"\bq=(\d+(?:\.\d+)?)", txt)
        q = float(m.group(1)) if m else val.get(sid, 0.5)
        out.append({"item_id": f"strat:{sid}", "text": txt[:400], "species": sp, "source": "strategies.db",
                    "q_value": round(min(1.0, q), 4), "modality": "text"})
    return out


def load_skillbank(path: str = SKILL) -> list[dict]:
    out = []
    for ln in Path(path).read_text().splitlines():
        r = json.loads(ln)
        if "instruction" not in r:
            continue
        out.append({"item_id": f"skill:{r['task_id']}", "text": f"[{r['family']}] " + re.sub(r"\s+", " ", r["instruction"])[:300],
                    "species": r["family"], "source": "servelearn.skillbank", "q_value": float(r.get("reward", 0.0)),
                    "modality": "text"})
    return out


def paraphrase(t: str) -> str:
    return " ".join(SYN.get(w.lower(), w) for w in t.split())


def conflict_of(it: dict, k: int) -> dict:
    verb, a, b = ROUTES[k % len(ROUTES)]
    return {"a": f"Policy: {verb} {a} for: {it['text'][:160]}", "b": f"Policy: do not {verb}; {verb} {b} for: {it['text'][:160]}"}


def build() -> dict:
    rng = random.Random(SEED)
    strat, skill = load_strategies(), load_skillbank()
    # dedupe by text so unrelated pairs are truly unrelated
    seen, pool = set(), []
    for it in strat + skill:
        if it["text"] not in seen:
            seen.add(it["text"])
            pool.append(it)
    cand = []
    for r in range(20):
        n = rng.randint(8, 16)
        items = rng.sample(strat, n // 2 + n % 2) + rng.sample(skill, n // 2)
        rng.shuffle(items)
        cand.append({"room_id": f"cand{r:02d}", "kind": "candidate", "items": items})
    # adjudication: disjoint entity pools for dev/heldout
    ids = sorted(range(len(pool)), key=lambda i: pool[i]["item_id"])
    rng.shuffle(ids)
    half = len(ids) // 2
    pools = {"dev": ids[:half], "heldout": ids[half:]}
    adj = []
    for r in range(16):
        split = "dev" if r < 8 else "heldout"
        src = pools[split]
        n = rng.randint(8, 12)
        base = [pool[src.pop()] for _ in range(n - 4)]
        items = [dict(b) for b in base]
        pairs = []
        d_exact = dict(base[0], item_id=base[0]["item_id"] + "#dupx", source="dup_exact")
        d_para = dict(base[1], item_id=base[1]["item_id"] + "#dupp", text=paraphrase(base[1]["text"]), source="dup_paraphrase")
        c = conflict_of(base[2], r)
        ca = dict(base[2], item_id=base[2]["item_id"] + "#ca", text=c["a"], source="conflict_a")
        cb = dict(base[2], item_id=base[2]["item_id"] + "#cb", text=c["b"], source="conflict_b", q_value=round(base[2]["q_value"] * 0.5, 4))
        items += [d_exact, d_para, ca, cb]
        order = list(range(len(items)))
        rng.shuffle(order)
        items = [items[i] for i in order]
        pos = {it["item_id"]: k for k, it in enumerate(items)}
        pairs += [{"i": pos[base[0]["item_id"]], "j": pos[d_exact["item_id"]], "label": "duplicate"},
                  {"i": pos[base[1]["item_id"]], "j": pos[d_para["item_id"]], "label": "duplicate"},
                  {"i": pos[ca["item_id"]], "j": pos[cb["item_id"]], "label": "conflict"}]
        for p in pairs:
            p["i"], p["j"] = sorted((p["i"], p["j"]))
        adj.append({"room_id": f"adj{r:02d}", "kind": "adjudication", "split": split, "items": items,
                    "pairs": pairs, "entity_ids": sorted(b["item_id"] for b in base)})
    return {"seed": SEED, "n_strategies_total": len(strat), "n_skillbank": len(skill),
            "candidate_rooms": cand, "adjudication_rooms": adj}


def canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def main() -> int:
    obj = build()
    obj["sha256"] = hashlib.sha256(canonical(obj).encode()).hexdigest()
    OUT.write_text(json.dumps(obj, indent=1, sort_keys=True))
    again = dict(build())
    assert hashlib.sha256(canonical(again).encode()).hexdigest() == obj["sha256"], "non-deterministic"
    print(f"wrote {OUT} sha256={obj['sha256']} cand={len(obj['candidate_rooms'])} adj={len(obj['adjudication_rooms'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
