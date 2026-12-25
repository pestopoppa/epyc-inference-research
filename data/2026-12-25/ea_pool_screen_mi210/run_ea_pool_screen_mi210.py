"""Run from this directory against bash launch.sh. Use full, screen, spans, then receipt."""

import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, "/mnt/raid0/llm/epyc-inference-research/scripts/benchmark")
from niah_scorer import score_lenient, score_strict

MAN = Path("ea_pool_60items.json")
RESULTS = Path("results.jsonl")
PATCH = Path("ea_pool_screen_v14.patch")
RECEIPT = Path("EA-POOL-SCREEN-MI210.json")
LOG = Path("server.log")
KINDS = ["niah", "lookup", "binding"]
ARMS = {
    "E1": {},
    "P7": {"pool_kernel": 7},
    "P15": {"pool_kernel": 15},
    "P63": {"pool_kernel": 63},
    "R32": {"keep_last": 32},
    "CE10": {"chunk_size": 10, "keep_last": 32},
    "RT": {"random": "token"},
    "RS": {"random": "span", "rand_span": 64},
    "NOEVICT_MASK": {"mask_only": True},
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def post(path, **body):
    req = urllib.request.Request(
        "http://127.0.0.1:18315/" + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)


def tokens(s):
    return post("tokenize", content=s, add_special=False, parse_special=True)["tokens"]


def generate():
    rng = random.Random(20261121)
    paragraphs = [
        re.sub(r" +([.,?!])", r"\1", p.strip().replace(" @-@ ", "-"))
        for p in Path("../../data/wiki.test.raw").read_text().splitlines()
        if 350 < len(p) < 1300
    ]
    items = []
    for i in range(20):
        for kind in KINDS:
            num = str(rng.randrange(1000000, 10000000))
            depth = 0.1 + 0.8 * i / 19
            text = "\n\n".join(rng.sample(paragraphs, 50))
            text = text[: text.rfind(". ", 18000, 19800) + 1]

            if kind == "niah":
                inserts = [(depth, f"The secret magic number is {num}.")]
                question = "What is the secret magic number?"
            elif kind == "lookup":
                key = str(uuid.UUID(int=rng.getrandbits(128), version=4))
                inserts = [(depth, f"Registry entry: {key} -> {num}")]
                for j in range(6):
                    inserts.append(
                        (
                            (j + 1) / 7,
                            f"Registry entry: {uuid.UUID(int=rng.getrandbits(128), version=4)} -> {rng.randrange(1000000, 10000000)}",
                        )
                    )
                question = f"What is the registry code for key {key}?"
            else:
                a, b = rng.sample(
                    [
                        "ALDER",
                        "SABLE",
                        "NOVA",
                        "CEDAR",
                        "QUARTZ",
                        "EMBER",
                        "RAVEN",
                        "PEARL",
                    ],
                    2,
                )
                inserts = [
                    (depth / 2, f"Variable assignment: {a} = {num}"),
                    (0.5 + depth / 2, f"Variable assignment: {b} = {a}"),
                ]
                question = f"Resolve the variable assignments. What is the numeric value of {b}?"
            for d, entry in sorted(inserts, reverse=True):
                k = text.find(" ", int(len(text) * d))
                # Adjacent target and distractor depths may land inside a previous record.
                start = text.rfind("Registry entry:", 0, k)
                if start >= 0 and k < text.find("\n", start):
                    k = start
                text = text[:k] + "\n\n" + entry + "\n\n" + text[k:]
            prefix = (
                "<|im_start|>user\nRead these excerpts and records carefully.\n\n"
                + text
                + "\n\nEnd of excerpts."
            )
            suffix = (
                "\n\n"
                + question
                + " Reply with only the seven digits, without explanation or punctuation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            ids = tokens(prefix)
            assert 4000 <= len(ids) <= 6000, (kind, i, len(ids))
            items.append(
                {
                    "id": f"{kind}-{i:02}",
                    "kind": kind,
                    "expected": num,
                    "prefix": prefix,
                    "suffix": suffix,
                    "n": len(ids),
                    "depths": [d for d, _ in inserts],
                }
            )
    MAN.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n")
    Path("manifest.sha256").write_text(sha(MAN) + "  " + str(MAN) + "\n")


def slot(action, **kw):
    return post("slots/0?action=" + action, **kw)


def complete(prompt, n):
    return post(
        "completion",
        prompt=prompt,
        n_predict=n,
        temperature=0.0,
        seed=42,
        cache_prompt=True,
        id_slot=0,
    )


def full(item):
    slot("erase")
    ids = tokens(item["prefix"])
    snapshot = Path("slots") / (item["id"] + ".bin")
    key = snapshot.with_suffix(".sha256")
    digest = hashlib.sha256(item["prefix"].encode()).hexdigest()
    if snapshot.exists() and key.exists() and key.read_text() == digest:
        assert slot("restore", filename=snapshot.name)["n_restored"] == len(ids)
        return answer(item, ids)
    response = complete(ids, 1)
    assert response["timings"]["prompt_n"] == item["n"], response["timings"]
    saved = slot("save", filename=item["id"] + ".bin")
    assert saved["n_saved"] == len(ids), saved
    key.write_text(digest)
    return answer(item, ids)


def answer(item, ids):
    suffix = tokens(item["suffix"])
    response = complete(ids + suffix, 32)
    t = response["timings"]
    assert t["prompt_n"] == len(suffix), (t, len(suffix))
    return {"response": response["content"], "timings": t}


def thermal(limit=72):
    while True:
        s = subprocess.check_output(
            ["taskset", "-c", "0-3", "rocm-smi", "-d", "1", "--showtemp"], text=True
        )
        temps = [float(v) for v in re.findall(r"Sensor HBM \d+\) \(C\): ([\d.]+)", s)]
        with open("thermal.jsonl", "a") as out:
            print(json.dumps([time.time(), temps]), file=out)
        if max(temps) <= limit:
            return
        time.sleep(4)


def save(item, arm, keep, r):
    r.update(
        id=item["id"],
        kind=item["kind"],
        arm=arm,
        keep=keep,
        manifest=sha(MAN),
        strict=score_strict(r["response"], item["expected"]),
        lenient=score_lenient(r["response"], item["expected"]),
    )
    with RESULTS.open("a") as out:
        print(json.dumps(r), file=out)
    print(
        time.strftime("%T"),
        arm,
        keep,
        item["id"],
        r["strict"],
        repr(r["response"])[:45],
        flush=True,
    )


def records():
    return (
        [json.loads(s) for s in RESULTS.read_text().splitlines()]
        if RESULTS.exists()
        else []
    )


def run_full():
    if not MAN.exists():
        generate()
    done = {r["id"] for r in records() if r["arm"] == "FULL"}
    for item in json.loads(MAN.read_text()):
        if item["id"] in done:
            continue
        thermal(66)
        save(item, "FULL", 1.0, dict(full(item), n_evicted=0, n_masked=0))


if __name__ == "__main__" and sys.argv[1] == "full":
    run_full()


def decision(score, full_score):
    return "KEEP" if score >= full_score - 3 else "DROP"


def verdict(scores):
    cutoff = scores["FULL"] - 3
    best = max(scores[a] for a in ("P7", "P15", "P63", "R32", "CE10"))
    if scores["RS"] < 30 and scores["NOEVICT_MASK"] >= cutoff and scores["E1"] < cutoff:
        return "mechanics"
    if best >= cutoff and best > scores["RS"] and best > scores["E1"]:
        return "scoring"
    if (
        scores["NOEVICT_MASK"] == scores["E1"]
        and scores["E1"] < cutoff
        and scores["RS"] > scores["E1"]
    ):
        return "scoring"
    return "inconclusive"


def compressed(item, arm, keep, e1):
    ids = tokens(item["prefix"])
    assert len(ids) == item["n"]
    slot("erase")
    restored = slot("restore", filename=item["id"] + ".bin")
    assert restored["n_restored"] == len(ids), restored
    params = {
        "keep_ratio": keep,
        "keep_first": 8,
        "keep_last": 0,
        "pool_kernel": 1,
        "rand_seed": 42,
        "compact_positions": False,
        "use_covariance": True,
        "screen_prefix": hashlib.sha256(item["prefix"].encode()).hexdigest(),
    }
    params.update(ARMS[arm])
    mask = arm == "NOEVICT_MASK"
    if mask and e1 and e1["refused"]:
        params["refused_tail"] = e1["refused"][0][0]
    offset = LOG.stat().st_size
    data = slot("compact", **params)
    with LOG.open("rb") as f:
        f.seek(offset)
        trace = f.read().decode(errors="replace")
    found = re.search(r"EA_EXCLUDED (\d+) ([\d,-]+)", trace)
    assert found and int(found[1]) == len(ids), (data, trace[-300:])
    excluded = [[int(v) for v in x.split("-")] for x in found[2].strip(",").split(",")]
    refused = [
        [int(a), int(b)] for a, b in re.findall(r"EA_REFUSED (\d+) (\d+)", trace)
    ]
    assert all(b == len(ids) for a, b in refused)
    count = sum(b - a for a, b in excluded)
    assert data["am_beta_env"] and not data["compact_positions"]
    assert data["pos_max_after"] == len(ids) - 1, data
    assert count > 0 and data["n_evicted"] == (0 if mask else count), data
    assert data["n_beta_set"] == (count if mask else 0), data
    if mask and e1:
        assert excluded == e1["excluded"]
    return dict(
        answer(item, ids),
        params=params,
        excluded=excluded,
        refused=refused,
        n_evicted=data["n_evicted"],
        n_masked=data["n_beta_set"],
        compact=data,
    )


def run_screen():
    items = json.loads(MAN.read_text())
    rows = records()
    assert all(r["manifest"] == sha(MAN) for r in rows)
    done = {(r["arm"], r["keep"], r["id"]): r for r in rows}
    full_score = sum(done["FULL", 1.0, item["id"]]["strict"] for item in items)
    assert full_score >= 54
    arms = list(ARMS)
    for keep in [0.8, 0.5]:
        if not arms:
            break
        for item in items:
            for arm in arms:
                key = arm, keep, item["id"]
                if key in done:
                    continue
                if (
                    arm == arms[0]
                    or int(
                        next(
                            Path("/sys/bus/pci/devices/0000:43:00.0/hwmon").glob(
                                "*/temp3_input"
                            )
                        ).read_text()
                    )
                    > 72000
                ):
                    thermal(70)
                r = compressed(item, arm, keep, done.get(("E1", keep, item["id"])))
                save(item, arm, keep, r)
                done[key] = r
        arms = [
            a
            for a in arms
            if decision(
                sum(done[a, keep, t["id"]]["strict"] for t in items), full_score
            )
            == "KEEP"
        ]
        print("passing", keep, arms, flush=True)


if __name__ == "__main__" and sys.argv[1] == "screen":
    run_screen()


def locate_values():
    """Verify answer-token boundaries against the full prefix before counting drops."""
    spans = {}
    for item in json.loads(MAN.read_text()):
        prefix = item["prefix"]
        before = prefix[: prefix.index(item["expected"])]
        ids = tokens(prefix)
        left = tokens(before)
        value = tokens(item["expected"])
        assert len(value) == 7 and ids[: len(left) + 7] == left + value
        spans[item["id"]] = [len(left), len(left) + 7]
    Path("value_spans.json").write_text(json.dumps(spans, indent=2) + "\n")


def value_coverage(rows):
    spans = json.loads(Path("value_spans.json").read_text())
    counts = {"intact": [0, 0], "partial": [0, 0], "all_hidden": [0, 0]}
    for r in rows:
        start, end = spans[r["id"]]
        hidden = sum(
            max(0, min(end, b) - max(start, a)) for a, b in r.get("excluded", [])
        )
        label = "intact" if not hidden else "all_hidden" if hidden == 7 else "partial"
        counts[label][0] += int(r["strict"])
        counts[label][1] += 1
    return {k: {"correct": v[0], "n": v[1]} for k, v in counts.items()}


def summary(rows):
    assert len(rows) == len({r["id"] for r in rows}) == 60

    def stats(field):
        v = [r[field] for r in rows]
        return {
            "min": min(v),
            "max": max(v),
            "total": sum(v),
            "positive": sum(x > 0 for x in v),
        }

    return {
        "n": len(rows),
        "answer_digit_visibility": value_coverage(rows),
        "correct": sum(r["strict"] for r in rows),
        "lenient": sum(r["lenient"] for r in rows),
        "format_gap": sum(r["lenient"] - r["strict"] for r in rows),
        "by_probe": {
            k: sum(r["strict"] for r in rows if r["kind"] == k) for k in KINDS
        },
        "n_evicted": stats("n_evicted"),
        "n_masked": stats("n_masked"),
        "refused_ranges": sum(len(r.get("refused", [])) for r in rows),
        "refused_positions": sum(b - a for r in rows for a, b in r.get("refused", [])),
        "items": {r["id"]: int(r["strict"]) for r in rows},
    }


def receipt():
    rows = records()
    manifest = json.loads(MAN.read_text())
    ids = {t["id"]: t for t in manifest}
    digest = sha(MAN)
    assert len(ids) == 60 and Path("manifest.sha256").read_text().split()[0] == digest
    groups = {}
    for r in rows:
        t = ids[r["id"]]
        assert r["kind"] == t["kind"] and r["manifest"] == digest
        assert score_strict(r["response"], t["expected"]) == r["strict"]
        assert score_lenient(r["response"], t["expected"]) == r["lenient"]
        assert r["timings"]["cache_n"] == t["n"]
        groups.setdefault((r["arm"], r["keep"]), []).append(r)
        if r["arm"] != "FULL":
            masked = r["arm"] == "NOEVICT_MASK"
            n = sum(b - a for a, b in r["excluded"])
            assert n > 0 and (r["n_evicted"], r["n_masked"]) == (
                (0, n) if masked else (n, 0)
            )
    table = {"FULL": {"1.0": summary(groups["FULL", 1.0]), "decision": "CONTROL"}}
    scores = {"FULL": table["FULL"]["1.0"]["correct"]}
    assert scores["FULL"] >= 54
    passing = []
    for arm in ARMS:
        s = summary(groups[arm, 0.8])
        scores[arm] = s["correct"]
        table[arm] = {"0.8": s, "decision": decision(s["correct"], scores["FULL"])}
        if table[arm]["decision"] == "KEEP":
            passing.append(arm)
            table[arm]["0.5"] = summary(groups[arm, 0.5])
    assert len(groups) == len(table) + len(passing)
    e1 = {r["id"]: r for r in groups["E1", 0.8]}
    masks = groups["NOEVICT_MASK", 0.8]
    assert all(r["excluded"] == e1[r["id"]]["excluded"] for r in masks)
    m3 = {"triggered": len(passing) >= 2, "passing": passing}
    if m3["triggered"]:
        m3["measurements"] = json.loads(Path("m3.json").read_text())
    best = max(("P7", "P15", "P63", "R32", "CE10"), key=scores.get)
    paired = sum(r["response"] == e1[r["id"]]["response"] for r in masks)
    return {
        "task": "EA-POOL-SCREEN",
        "model": "Qwen3.8-27B-Q8_0",
        "base": "3be46ad2aeaff3f2907535607935b1ed50b7249c",
        "reference_commits": ["e8b02e451", "c9f2e34ce", "b636468e9", "eebec26a0"],
        "manifest_sha256": digest,
        "answer_spans_sha256": sha(Path("value_spans.json")),
        "patch_sha256": sha(PATCH),
        "results_sha256": sha(RESULTS),
        "content_proof": {
            "library": "libllama-server-impl.so",
            "strings": Path("proof.txt").read_text().split(),
            "binaries": {
                s.split()[1]: s.split()[0]
                for s in Path("binary.sha256").read_text().splitlines()
            },
        },
        "protocol": {
            "launch": Path("launch.sh").read_text(),
            "temperature": 0,
            "max_tokens": 32,
            "seed": 42,
            "corpus": "Local WikiText test prose, seeded 20261121, new three-probe cohort",
            "prefix_tokens": [
                min(t["n"] for t in manifest),
                max(t["n"] for t in manifest),
            ],
            "metric": "niah_scorer.score_strict, counts out of 60 (20 per probe). Lenient and format gap also in items.",
            "keep_rule": "KEEP iff correct at 0.8 >= FULL - 3",
            "threshold": scores["FULL"] - 3,
            "arms": ARMS,
            "method": "Save FULL prefix before question. Restore each arm independently, reuse raw EA scores by prefix SHA-256, then evaluate only the question and answer. Fractions apply after 8 sinks and protected tail. Whole groups may overshoot and pooled ties may undershoot.",
            "mechanics": "Gapped seq_rm calls recurrent memory first. Refused tail ranges stay visible and are excluded from removal counts. Mask sets beta to negative infinity for the same successfully removed positions, without shifting or deleting any KV.",
        },
        "table": table,
        "m3": m3,
        "matching_sets": len(masks),
        "matching_strict": sum(r["strict"] == e1[r["id"]]["strict"] for r in masks),
        "raw_disagreements": [
            r["id"] for r in masks if r["response"] != e1[r["id"]]["response"]
        ],
        "interpretation": (
            f"{best} gains {scores[best]-scores['E1']} items over E1 and {scores[best]-scores['RS']} over random spans. "
            f"E1 partially hides the answer on {table['E1']['0.8']['answer_digit_visibility']['partial']['n']} items. "
            "The paired mask comparison isolates the effect of physical removal for E1. A one-item margin over random spans is weak evidence of a pooling advantage."
        ),
        "physical_items": sum(r["n_evicted"] > 0 for r in rows),
        "mask_items": sum(r["n_masked"] > 0 for r in rows),
        "silent_no_ops": sum(
            r["arm"] != "FULL" and not (r["n_evicted"] or r["n_masked"]) for r in rows
        ),
        "matching_responses": sum(
            r["response"] == e1[r["id"]]["response"] for r in masks
        ),
        "verdict": verdict(scores),
        "one_line": f"{verdict(scores)} — E1 {scores['E1']}/60 and same-set masking {scores['NOEVICT_MASK']}/60 matched on {paired}/60 raw responses. {best} {scores[best]}/60 vs random spans {scores['RS']}/60 and FULL {scores['FULL']}/60.",
        "follow_up_0.5": passing,
        "operational_notes": [
            "The pilot reached 86 C HBM between readings. Paused and reduced monitoring interval to every prefill. The final run waits for <=66 C before FULL prefill and samples HBM for each group of arms with intervening memory-temperature checks.",
            "One pilot ROCm helper widened CPU affinity. Re-pinned it and restarted with HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0, verified all server threads on 0-3. Re-scored all controls after correcting one overlapping distractor. First 30 cached control answers exactly matched fresh prefill.",
            "The mask is static EA top-k via AM beta, not query-adaptive H12. This is a new cohort and cannot establish historical failure rates.",
        ],
        "dispositions": {
            "EA-HYBRID-FOLD-GUARD": "Retain. This screen does not certify a safe served EA ladder or release caller protections.",
            "KVC-GDN-SCORER-REPLAY-1": "Start with saved-prefix GateSight overlap and teacher-forced KL."
            if verdict(scores) != "mechanics"
            else "Defer eviction replay until the physical path is repaired. Keep the non-evicting comparison.",
        },
    }


if __name__ == "__main__" and sys.argv[1] == "spans":
    locate_values()

if __name__ == "__main__" and sys.argv[1] == "receipt":
    RECEIPT.write_text(json.dumps(receipt(), indent=2) + "\n")
