"""Freeze offline data and exact-length token assembly recipes."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path("/mnt/raid0/llm/data")
HF = Path("/mnt/raid0/llm/cache/huggingface/datasets")
LENGTHS = (2048, 8192, 16384, 32768)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_manifest(path):
    value = json.loads(path.read_bytes())
    claimed = value.pop("sha256")
    if claimed != digest(value) or value["schema"] != 1:
        raise ValueError("Invalid manifest hash or schema")
    return value | {"sha256": claimed}


def dataset(pattern):
    import pyarrow as pa

    (path,) = sorted(HF.glob(pattern))
    with pa.memory_map(str(path)) as source:
        rows = pa.ipc.open_stream(source).read_all().to_pylist()
    return rows, hashlib.sha256(path.read_bytes()).hexdigest()


def formatted(stem, choices):
    return (
        stem
        + "\n"
        + "\n".join(f"{letter}. {text}" for letter, text in zip("ABCDE", choices))
    )


def short_items(tables, split):
    start = split * 12
    for name, rows in tables.items():

        def render(row, name=name):
            if name == "hellaswag":
                return formatted(row["ctx"], row["endings"]), "ABCD"[int(row["label"])]
            choices = row["choices"]
            answer = "ABCDE"[choices["label"].index(row["answerKey"])]
            return formatted(row["question"], choices["text"]), answer

        examples = [render(row) for row in rows[24 + split * 12 : 36 + split * 12]]
        demo = "\n\n".join(
            f"{question}\nAnswer: {answer}" for question, answer in examples
        )
        for index, row in enumerate(rows[start : start + 12], start):
            question, answer = render(row)
            yield {
                "kind": "short",
                "group": name,
                "source_row": index,
                "answer": answer,
                "prompt": f"Choose the best option. Reply with its letter only.\n\n{demo}\n\n{question}\nAnswer:",
            }


def build(split, corpus, tables, sources):
    rng = random.Random(410200 + split)
    words = corpus.split()
    items = list(short_items(tables, split))
    materials = ("cedar", "limestone", "copper", "slate", "willow", "clay", "linen")
    actions = ("inspected", "catalogued", "measured", "cleaned", "photographed")
    for i, size in enumerate(LENGTHS):
        for kind, variant in (("passkey", i % 2), ("vt", 0), ("mhqa", 0)):
            tag = f"F{split}L{i}V{variant}"
            answer = str(
                100000
                + split * 400000
                + i * 12000
                + variant * 1000
                + rng.randrange(1000)
            )
            fact = f"\nThe passkey for archive {tag} is {answer}.\n"
            anchors = [[20 if variant == 0 else 76, fact]]
            query = f"What is the six-digit passkey for archive {tag}?"
            if kind == "vt":
                answer = f"opal{split}{i}"
                anchors = [
                    [17, f"\n{tag}_X1 points to {tag}_X2.\n"],
                    [47, f"\n{tag}_X2 points to {tag}_X3.\n"],
                    [74, f"\n{tag}_X3 stores {answer}.\n"],
                ]
                query = f"Follow pointers from {tag}_X1 until you reach a stored value. What is it?"
            if kind == "mhqa":
                answer = f"bay{split}{i}"
                anchors = [
                    [
                        13,
                        f"\nThe package from workshop {tag} was entrusted to courier C{tag}.\n",
                    ],
                    [69, f"\nCourier C{tag} delivered their package to {answer}.\n"],
                ]
                query = f"Which bay received the package from workshop {tag}?"
            lines = [
                f"In inventory {rng.randrange(100000, 999999)}, the survey crew {rng.choice(actions)} "
                f"the {rng.choice(materials)} sample beside the eastern storage rack. "
                "The clerk entered the finding in the ordinary maintenance register.\n"
                for _ in range(size // 16 + 32)
            ]
            items.append(
                {
                    "kind": kind,
                    "length": size,
                    "filler": "".join(lines),
                    "anchors": anchors,
                    "head": "Read these archive records and answer the question at the end.\n",
                    "tail": f"\n{query} Reply with the answer alone.\nAnswer:",
                    "answer": answer,
                }
            )
        if size == 8192:
            filler = " ".join(words[26000:52000])
            items.append(
                {
                    "kind": "teacher",
                    "length": size,
                    "filler": filler,
                    "anchors": [],
                    "head": "",
                    "tail": "",
                    "resume_offset": size // 2,
                    "resume_suffix": size // 4,
                }
            )
            items.append(
                {
                    "kind": "coherence",
                    "length": size,
                    "filler": filler,
                    "anchors": [],
                    "head": "Read the reference material below.\n",
                    "tail": "\nWrite a clear paragraph summarizing the opening topic of the reference.\nSummary:",
                }
            )
    for index, item in enumerate(items):
        item["id"] = f"{'holdout' if split else 'dev'}-{index:02}"
    manifest = {
        "schema": 1,
        "split": "holdout" if split else "dev",
        "sources": sources,
        "items": items,
    }
    return manifest | {"sha256": digest(manifest)}


def main():
    raw = (DATA / "wiki.test.raw").read_bytes()
    words = raw.decode().split()
    if len(words) < 208000:
        raise ValueError("Insufficient disjoint WikiText material")
    tables = {}
    sources = {"wikitext2": hashlib.sha256(raw).hexdigest()}
    for name, pattern in {
        "hellaswag": "Rowan___hellaswag/default/*/*/hellaswag-validation.arrow",
        "arc_challenge": "allenai___ai2_arc/ARC-Challenge/*/*/ai2_arc-validation.arrow",
    }.items():
        tables[name], sources[name] = dataset(pattern)
    for split in (0, 1):
        manifest = build(
            split,
            " ".join(words[split * 104000 : (split + 1) * 104000]),
            tables,
            sources,
        )
        path = ROOT / f"ds41_ced2_{manifest['split']}_manifest.json"
        data = canonical(manifest) + b"\n"
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite frozen {path.name}")
        path.write_bytes(data)
        print(path.name, manifest["sha256"])


if __name__ == "__main__":
    main()
