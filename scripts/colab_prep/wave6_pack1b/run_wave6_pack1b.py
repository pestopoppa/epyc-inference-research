"""Build the frozen cohorts or verify the Colab bundle without starting inference."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
RAID = Path("/mnt/raid0/llm")
BENCH = RAID / "views/epyc-inference-research-main/scripts/benchmark"
BUNDLE = ROOT / "pack1b_bundle.tar.gz"
CORE = ("information_extraction", "multi_session_reasoning", "knowledge_update",
        "temporal_reasoning", "summarization")
ARMS = ("full", "rag", "trace")
BUDGETS = (512, 1024, 2048)
FILES = ("run_wave6_pack1b.py", "remote_wave6_pack1b.py", "beam_scoring.py",
         "tulving_episodic_adapter.py", "dataset_adapters.py", "score_tulving_run.py",
         "belief_capture.py", "tulving_srs_comparison.py", "cj17.jsonl",
         "utm_v4.jsonl", "beam_turns.jsonl", "tulving_200ch.jsonl")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


def jsonl(rows):
    return "".join(encode(row) + "\n" for row in rows).encode()


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def prepare_beam():
    import pyarrow.parquet as pq
    from beam_scoring import coerce_nugget_verdict
    from long_context_adapters import _beam_parse_probing_questions

    parquet = RAID / "data/eval/beam/data/100K-00000-of-00001.parquet"
    baseline = RAID / "tmp/colab_results/wave4b_m12b_beam_v6_20261225/beam.jsonl"
    conversations = {}
    questions = {}
    for conv in pq.read_table(parquet, columns=["conversation_id", "chat",
                                                "probing_questions"]).to_pylist():
        cid = conv["conversation_id"]
        messages = [msg for batch in conv["chat"] for msg in batch]
        conversations[cid] = [
            {"id": f"T{i:04d}", "source_id": msg["id"], "source_index": msg["index"],
             "role": msg["role"], "text": msg["content"]}
            for i, msg in enumerate(messages, 1)
        ]
        probing = _beam_parse_probing_questions(conv["probing_questions"], cid)
        for ability in CORE:
            for index, row in enumerate(probing[ability]):
                qid = f"beam_100K_{cid}_{ability}_{index}"
                questions[qid] = {"id": qid, "conversation": cid, "ability": ability,
                                  "question": row["question"], "rubric": row["rubric"]}
    existing = {}
    records = read_rows(baseline)
    manifest = records[0]["manifest"]
    if (manifest["split"] != "100K"
            or manifest["candidate"]["model"] != "Qwen4-35B-A3B"
            or manifest["judge"]["model"] != "gemma-3-12b-it"
            or manifest["dataset_files_sha256"][f"data/{parquet.name}"] !=
            hashlib.sha256(parquet.read_bytes()).hexdigest()
            or manifest["scorer_sha256"] !=
            hashlib.sha256((BENCH / "beam_scoring.py").read_bytes()).hexdigest()):
        raise ValueError("Archived answer provenance disagrees with local BEAM data or scorer")
    for record in records[1:]:
        arm, qid = record["key"].split("/", 1)
        if arm not in ARMS or qid not in questions:
            continue
        value = record["value"]
        verdict = value["verdict"]
        item = questions[qid]
        if (verdict["question_id"] != qid or verdict["ability"] != item["ability"]
                or value["ingest"]["split"] != "100K"
                or value["ingest"]["context_mode"] != arm
                or len(verdict["nugget_verdicts"]) != len(item["rubric"])
                or (arm, qid) in existing):
            raise ValueError(f"Unbound BEAM result {arm}/{qid}")
        existing[arm, qid] = {
            "arm": arm, **item, "answer": value["answer"],
            "gemma": [coerce_nugget_verdict(x) for x in verdict["nugget_verdicts"]],
        }
    rng = random.Random(18)
    cj, utm = [], []
    for ability in CORE:
        pool = sorted(qid for qid, q in questions.items() if q["ability"] == ability)
        paired = [qid for qid in pool if all((arm, qid) in existing for arm in ARMS)]
        for qid in rng.sample(paired, 8):
            cj.extend(existing[arm, qid] for arm in ARMS)
        # One distinct conversation per ability draw.
        by_conv = {}
        for qid in pool:
            by_conv.setdefault(questions[qid]["conversation"], []).append(qid)
        for cid in rng.sample(sorted(by_conv), 12):
            utm.append(questions[rng.choice(by_conv[cid])])
    turns = [{"conversation": cid, "turns": conversations[cid]}
             for cid in sorted({q["conversation"] for q in utm})]
    return cj, utm, turns


def prepare_tulving():
    from tulving_episodic_adapter import TulvingEpisodicAdapter
    from tulving_trace_retriever import TraceFTSChapterRetriever

    adapter = TulvingEpisodicAdapter(chapters=200, context_mode="none")
    adapter._ensure_loaded()
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        retriever = TraceFTSChapterRetriever(adapter._book_text, db_dir=temp,
                                              orchestrator_root=RAID / "epyc-orchestrator")
        yield {"provenance": adapter.provenance(), "retrieval_top_k": 5,
               "chapters": dict(retriever.chapters)}
        for index, raw in enumerate(adapter._dataset):
            row = adapter._row_to_prompt(index, raw)
            hits = retriever.search(str(raw["question"]).strip(), cue=str(raw["cue"]), top_k=5)
            yield {k: row[k] for k in ("id", "prompt", "metadata")} | {
                "hits": sorted(chapter for chapter, _ in hits)}


def atomic_tar(path, files):
    tmp = path.with_name(path.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as archive:
        for name, body in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    tmp.replace(path)


def build_bundle(path):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(BENCH))
    cj, utm, turns = prepare_beam()
    files = {name: (ROOT / name if (ROOT / name).is_file() else BENCH / name).read_bytes()
             for name in FILES if name.endswith(".py")}
    files.update({"cj17.jsonl": jsonl(cj), "utm_v4.jsonl": jsonl(utm),
                  "beam_turns.jsonl": jsonl(turns),
                  "tulving_200ch.jsonl": jsonl(prepare_tulving())})
    files["manifest.json"] = encode({
        "schema": 1, "beam_split": "100K", "selection_seed": 18,
        "gemma_source": "wave4b_m12b_beam_v6_20261225/beam.jsonl",
        "figshare": "https://ndownloader.figshare.com/files/51825077",
        "sha256": {name: hashlib.sha256(body).hexdigest() for name, body in files.items()},
    }).encode()
    verify_files(files)
    atomic_tar(path, files)


def verify_files(files):
    manifest = json.loads(files["manifest.json"])
    actual = {name: hashlib.sha256(files[name]).hexdigest() for name in FILES}
    if set(files) != {*FILES, "manifest.json"} or manifest["sha256"] != actual:
        raise ValueError("Bundle file list or digest mismatch")
    cj, utm, turns, book = (
        [json.loads(line) for line in files[name].splitlines()]
        for name in ("cj17.jsonl", "utm_v4.jsonl", "beam_turns.jsonl", "tulving_200ch.jsonl")
    )
    header, *tulving = book
    if (Counter((r["arm"], r["ability"]) for r in cj) !=
            {(arm, ability): 8 for arm in ARMS for ability in CORE}
            or len({(r["arm"], r["id"]) for r in cj}) != 120
            or any({r["id"] for r in cj if r["arm"] == arm} !=
                   {r["id"] for r in cj if r["arm"] == "full"} for arm in ARMS)
            or any(len(r["gemma"]) != len(r["rubric"]) for r in cj)
            or Counter(r["ability"] for r in utm) != {ability: 12 for ability in CORE}
            or len({r["id"] for r in utm}) != 60
            or {r["conversation"] for r in utm} != {r["conversation"] for r in turns}
            or len(tulving) != 686 or len({r["id"] for r in tulving}) != 686
            or header["provenance"]["chapters"] != 200
            or len(header["chapters"]) != header["provenance"]["book_chapters"]
            or any(len(r["hits"]) > header["retrieval_top_k"]
                   or any(str(hit) not in header["chapters"] for hit in r["hits"])
                   for r in tulving)):
        raise ValueError("Unexpected cohort, stratum or passage references")
    return {"cj17_answers": len(cj), "utm_v4_questions": len(utm),
            "utm_v4_trials": len(utm) * 2 * len(BUDGETS), "m12a_pairs": len(tulving),
            "tulving_jsonl_bytes": len(files["tulving_200ch.jsonl"]),
            "cj17_jsonl_bytes": len(files["cj17.jsonl"])}


def load_bundle(path):
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if (len(members) != len(FILES) + 1 or
                {m.name for m in members} != {*FILES, "manifest.json"} or
                any(not m.isfile() for m in members)):
            raise ValueError("Unexpected bundle members")
        files = {m.name: archive.extractfile(m).read() for m in members}
    verify_files(files)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-bundle", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    args = parser.parse_args()
    if args.build_bundle:
        build_bundle(args.bundle)
    files = load_bundle(args.bundle)
    print(encode(verify_files(files) | {"bundle_bytes": args.bundle.stat().st_size,
                                       "box_order": ["CJ-17", "UTM-V4", "M-12a"]}))


if __name__ == "__main__":
    main()
