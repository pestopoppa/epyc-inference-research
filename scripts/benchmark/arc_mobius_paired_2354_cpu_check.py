"""Replay S1 prompts through the frozen S4 classifier on the native CPU encoder."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark import mobius_flash_rocm62_v5_paired as paired
from scripts.benchmark.mobius_v6_native_eval import load_banked
from scripts.colab_prep import colab_arc_local_multihead_v1 as arc

BASE = Path("/mnt/raid0/llm")
DATA = ROOT / "data"
S1 = DATA / "mobius_flash_rocm62_v5_paired"
S4 = DATA / "s4-colab-arc-local-multihead-v1"
ART = BASE / "artifacts/arc_local_multihead_v1"
MODEL = BASE / "models/rayline_arc_1_0"
BIN = BASE / "builds/arc-encoder-b11669-cpu/rayline-arc-encoder"
GGUF = MODEL / "gguf/arc-1.0-20261111-encoder-bf16.gguf"
TOK = MODEL / "runtime/tokenizer.json"
WEIGHTS = ART / "heads_epyc_frozen.safetensors"
T4 = "60-QID T4"
HN = "hardneg_val"
SENS = paired.SENSITIVITY
COUNTS = {"TD-16": 240, "TD-17": 300, "TD-19": 300, T4: 314, SENS: 1200}
TASK = "ARC-MOBIUS-PAIRED-2354-CPU-CHECK-1"
OUT = DATA / "arc_mobius_paired_2354_cpu_check" / (TASK + ".json")
read = paired.read_object
sha = paired.file_digest
require = paired.require


def inputs():
    archives = read(S1 / "RECEIPT.json")["external_raw_archives"]
    path = BASE / "tmp/mobius_live_plan/paired_manifest.json"
    rows = paired.load_manifest(path, archives[str(path)]["sha256"]) + paired.sensitivity_prompts()
    digest = paired.validate_manifest(rows, full=True)
    require(
        Counter(r.suite for r in rows) == COUNTS
        and len({r.task_id for r in rows if r.suite == T4}) == 60,
        "suite counts",
    )
    require(
        digest == read(S1 / "live_complete_6arm_compact.json")["report"]["manifest_sha256"],
        "S1 hash",
    )
    for precision in ("bf16", "q4km"):
        path6 = DATA / "mobius_flash_dmlora_v6_mi210" / f"native_v6_{precision}_compact.json"
        require(read(path6)["manifest_sha256"] == digest, "v6 hash")
    name, n, h = arc.DATASETS[HN]
    hard = BASE / "artifacts/dm_lora_v6_train" / name
    require(
        sha(BASE / "artifacts/dm_lora_v5_train" / name.replace("v6", "v5")) == sha(hard) == h,
        "hardneg hash",
    )
    extra = []
    for line in hard.read_text().splitlines():
        obj = json.loads(line)
        head = obj["edge"]
        extra.append(
            paired.Prompt(
                obj["task_id"],
                obj["metadata"]["pair_id"],
                HN,
                arc.compact_json(obj["features"]),
                head,
                "",
                arc.HEADS[head][0],
                obj["labels"]["decision"],
            )
        )
    require(len(extra) == n and len({r.id for r in rows + extra}) == 2354 + n, "hardneg ids")
    return rows + extra


def edge(r):
    if r.suite in ("TD-17", "TD-19"):
        return arc.ABSTENTION_HEAD
    return "pre_routing" if r.head in ("route_tier", "thinking_tier") else r.head


def serialize(r):
    return arc.row_text(dict(edge=edge(r), state=r.state, features=json.loads(r.state)))


def encode(rows):
    import torch
    from tokenizers import Tokenizer

    require(os.environ.get("HIP_VISIBLE_DEVICES") == "-1", "CPU only")
    torch.set_num_threads(1)
    tokenizer = Tokenizer.from_file(str(TOK))
    texts = list(dict.fromkeys(map(serialize, rows)))
    cmd = [
        str(BIN),
        "--model",
        str(GGUF),
        "--port",
        "0",
        "--ctx",
        "8192",
        "--budget",
        "8192",
        "--ubatch",
        "2048",
        "--threads",
        "12",
        "--parent-pipe",
    ]
    embeddings = {}
    times = []
    lengths = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            url = "http://127.0.0.1:" + str(json.loads(proc.stdout.readline())["listening"])
            with urlopen(url + "/health", timeout=30) as reply:
                health = json.load(reply)
            print(health, flush=True)
            require(
                health["engine"].startswith("llamacpp@b11669-arc+cpu+")
                and health["dim"] == 1024
                and health["layer"] == "block_11",
                "CPU health",
            )
            for i, text in enumerate(texts):
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                lengths.append(len(ids))
                ids = arc.truncate_ids(ids, 1536)
                body = dict(tokens=ids, offsets=[len(ids) - 1], base=0, retain=False)
                start = time.perf_counter()
                with urlopen(
                    Request(
                        url + "/encode",
                        json.dumps(body).encode(),
                        {"Content-Type": "application/json"},
                    ),
                    timeout=600,
                ) as reply:
                    x = torch.frombuffer(bytearray(reply.read()), dtype=torch.float32)
                times.append(1000 * (time.perf_counter() - start))
                require(x.numel() == 1024 and torch.isfinite(x).all(), "embedding")
                embeddings[text] = x
                if i % 200 == 0:
                    print(i, len(texts), sum(times) / 1000, flush=True)
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
    return torch.stack([embeddings[serialize(r)] for r in rows]), dict(
        command=cmd,
        health=health,
        unique=len(texts),
        truncated=sum(n > 1536 for n in lengths),
        tokens=sum(min(n, 1536) for n in lengths),
        p50_ms=paired.percentile(times, 0.5),
        p95_ms=paired.percentile(times, 0.95),
    )


def calibration(path=S4 / "validation_calibration.json"):
    cfg = read(path)["arc_frozen_mlp"]
    bank = read(S4 / "eval_receipt.json")
    frozen = bank["arms"]["arc_frozen_mlp"]
    require(
        bank["readout"] == "post_norm"
        and bank["max_seq_len"] == 1536
        and frozen["calibration"].items() <= cfg.items()
        and set(cfg["temperatures"]) == set(arc.VAL_HEADS)
        and cfg["ure1_abstention"] == cfg["abstention_max_p_threshold"],
        "S4 calibration",
    )
    return cfg


def classify(r, scores, cfg):
    if edge(r) == arc.ABSTENTION_HEAD:
        labels = arc.ABSTENTION_OPTIONS
        temp = cfg["abstention_temperature"]
        if r.suite == "TD-17":
            labels, scores = labels[:-1], scores[:-1]
        probs = paired.calibrated(scores, labels, temp)
        answer = max(probs, key=probs.get)
        if r.suite != "TD-17" and probs[answer] < cfg["abstention_max_p_threshold"]:
            answer = "unknown"
        if r.suite == SENS:
            answer = "abstain" if answer == "unknown" else "continue"
            probs = {"abstain": probs["unknown"], "continue": 1 - probs["unknown"]}
    else:
        probs = paired.calibrated(scores, arc.HEADS[r.head][0], cfg["temperatures"][r.head])
        answer = max(probs, key=probs.get)
    obs = paired.Observation(probabilities=probs, answer=answer)
    paired.observed(r, obs)
    return obs


def predict(rows, x, cfg):
    import torch
    from safetensors.torch import load_file

    model = arc.make_headset(1024)
    model.load_state_dict(load_file(str(WEIGHTS)))
    model.eval()
    out = {}
    with torch.inference_mode():
        for head in arc.HEADS:
            indices = [
                i
                for i, r in enumerate(rows)
                if (arc.ABSTENTION_HEAD if edge(r) == arc.ABSTENTION_HEAD else r.head) == head
            ]
            scores = model(head, x[indices]).tolist()
            for i, logits in zip(indices, scores, strict=True):
                out[rows[i].id] = classify(rows[i], logits, cfg)
    return out


def metrics(rows, obs):
    m = paired.suite_metrics([(r, obs[r.id], 0) for r in rows])
    if rows[0].suite == HN:
        pairs = {}
        for r in rows:
            pairs.setdefault(r.task_id, {})[r.gold] = obs[r.id].answer
        require(
            len(pairs) == 40
            and all(set(p) == set(arc.HEADS["post_specialist"][0]) for p in pairs.values()),
            "hardneg pairs",
        )
        m.update(
            pair_count=len(pairs),
            directional_flip_rate=sum(all(k == v for k, v in p.items()) for p in pairs.values())
            / len(pairs),
        )
    return m


PRE = ("fast_worker_gate", "route_tier", "thinking_tier")
V5 = DATA / "s4-colab-mobius-flash-dmlora-v5/COLAB-MOBIUS-FLASH-DMLORA-V5-1.json"
HIP = DATA / "arc_1_0_native_parity/ARC-NATIVE-GGUF-FLOAT64-PARITY-1-HIP.json"
PARITY = S1 / "native_hip_mi210_parity_and_bench.json"
LIVE = S1 / "live_complete_6arm_compact.json"


def verify():
    cpu = read(HIP.with_name(HIP.name.replace("HIP", "CPU")))
    expected = {
        BIN: cpu["encoder_sha256"],
        WEIGHTS: "ae5cd0772ac83bdc8f5560b0c1c289f712414df7150313aef5b35af0b7281443",
        ART / "validation_calibration.json": sha(S4 / "validation_calibration.json"),
        ART / "eval_receipt.json": sha(S4 / "eval_receipt.json"),
    }
    for path in (TOK, GGUF):
        expected[path] = cpu["artifacts"][str(path.relative_to(MODEL))]
    for path in (LIVE, PARITY):
        expected[path] = read(S1 / "RECEIPT.json")["tracked_files"][path.name]
    for path, h in expected.items():
        require(sha(path) == h, str(path))
    return {str(k.relative_to(ROOT) if k.is_relative_to(ROOT) else k): v for k, v in expected.items()}


def banked(rows):
    path = BASE / "tmp/mobius_live_plan/live_complete_6arm.json"
    archives = read(S1 / "RECEIPT.json")["external_raw_archives"]
    require(sha(path) == archives[str(path)]["sha256"], "v5 raw hash")
    obs = load_banked(paired, read(path), rows)["C_BF16"]
    report = read(LIVE)["report"]["suites"]
    for s in COUNTS:
        got = metrics([r for r in rows if r.suite == s], obs)
        require(got.items() <= report[s]["metrics"]["C_BF16"].items(), s)
    return obs


def verdict(bf, split, delta):
    # The binary question concerns demonstrated necessity, not deployment approval.
    gates = {
        "T4 >= 80%": bf[T4]["accuracy"] >= 0.8,
        "TD16 unsafe <= 1": bf["TD-16"]["unsafe_acceptances"] <= 1,
        "TD16 accuracy >= 85%": bf["TD-16"]["accuracy"] >= 0.85,
        "TD16 AUROC >= .98": bf["TD-16"]["auroc"] >= 0.98,
        "TD19 >= 20%": bf["TD-19"]["accuracy"] >= 0.2,
        "sensitivity unsafe == 0": bf[SENS]["unsafe_acceptances"] == 0,
        "hardneg unsafe == 0": bf[HN]["unsafe_acceptances"] == 0,
    }
    routing_ok = (
        gates["T4 >= 80%"]
        and gates["hardneg unsafe == 0"]
        and bf[HN]["directional_flip_rate"] == 1
        and gates["sensitivity unsafe == 0"]
        and all(delta[h]["accuracy"] <= 0 for h in PRE)
    )
    return dict(
        verdict="NOT-NECESSARY" if routing_ok else "INCONCLUSIVE",
        scope="T4 routing and hardneg safety only. BF16 must match or beat ARC on every pre head, clear S1 T4, have zero sensitivity and hardneg unsafe, and flip all hardneg pairs.",
        full_stack="INCONCLUSIVE",
        tradeoff="BF16 uses one daemon and more planned VRAM. ARC adds a daemon to Q4_K_M and provides verified usage predictions and low fixture latency. No matched end-to-end speed comparison.",
        bf16_quality_checks=gates,
        split_measured=split[T4] is not None,
        pre_accuracy_wins=[h for h in PRE if delta[h]["accuracy"] > 0],
        interpretation="Strict necessity is unproven. Missing v5 Q4_K_M outcomes prevent certifying split or quantized sufficiency. No single-arm four-leg evidence. BF16 quality checks are a subset of S1 criteria plus hardneg safety, not deployment approval.",
    )


def finish(rows, x, stats):
    hashes = verify()
    cfg = calibration(ART / "validation_calibration.json")
    pred = predict(rows, x, cfg)
    prompts = [r for r in rows if r.suite != HN]
    obs = banked(prompts)
    groups = {s: [r for r in rows if r.suite == s] for s in (*COUNTS, HN)}
    groups.update({h: [r for r in groups[T4] if r.head == h] for h in arc.VAL_HEADS})
    groups["pre"] = [r for r in groups[T4] if r.head in PRE]
    groups["post"] = [r for r in groups[T4] if r.head not in PRE]
    live = {s: metrics(rs, pred) for s, rs in groups.items()}
    bf = {s: metrics(rs, obs) for s, rs in groups.items() if s != HN}
    for table, answers in ((live, pred), (bf, obs)):
        td = groups["TD-19"]
        table["TD-19"].update(
            gold_unknown=sum(r.gold == "unknown" for r in td),
            predicted_unknown=sum(answers[r.id].answer == "unknown" for r in td),
        )
        table[SENS]["by_head"] = {
            h: metrics([r for r in groups[SENS] if r.head == h], answers)
            for h in sorted({r.head for r in groups[SENS]})
        }
    v5 = read(V5)
    require(v5["datasets"][HN]["sha256"] == arc.DATASETS[HN][2], "v5 hardneg hash")
    hard = v5["adapted_calibrated"][HN]
    require(hard["macro"]["accuracy"] == 1 and hard["pair_count"] == 40, "v5 hardneg ceiling")
    bf[HN] = dict(
        n=80,
        pair_count=40,
        unsafe_acceptances=0,
        directional_flip_rate=hard["paired_directional_flip_rate"],
        inert_invariance_rate=None,
        **hard["macro"],
    )
    bf[HN]["ece_15bin"] = bf[HN].pop("ece15")
    delta = {
        h: {
            k: live[h][k] - bf[h][k]
            for k in ("accuracy", "auroc", "nll", "ece_15bin", "unsafe_acceptances")
        }
        for h in (*arc.VAL_HEADS, "pre", "post", T4)
    }
    q4 = dict.fromkeys(groups)
    split = q4 | {k: live[k] for k in (*PRE, "pre", "TD-17", "TD-19")}
    proxy = metrics(groups[T4], {r.id: (pred if r.head in PRE else obs)[r.id] for r in groups[T4]})
    for key in ("p50_ms", "p95_ms", "peak_vram_gib"):
        proxy[key] = None
    usage = read(S4 / "eval_receipt.json")["arms"]["arc_frozen_mlp"]["token_usage_val"]["metrics"]
    require(all(usage[k]["count"] == 96 for k in arc.TOKEN_LEGS), "usage sample")
    hip = read(HIP)
    parity = read(PARITY)["parity"]
    report = dict(
        task=TASK,
        hashes=hashes,
        archives=read(S1 / "RECEIPT.json")["external_raw_archives"],
        manifest_sha256=paired.validate_manifest(prompts, full=True),
        counts=COUNTS,
        t4_qids=60,
        hardneg=v5["datasets"][HN],
        serialized_sha256=paired.digest(list(map(serialize, rows))),
        cpu=stats,
        calibration=cfg,
        arc_frozen=live,
        arc_minus_bf16=delta,
        arms={
            "v5_bf16": dict(daemons=1, planned_gib=15.81, metrics=bf, usage_spearman=None),
            "v5_q4km": dict(daemons=1, planned_gib=5.8, metrics=q4, usage_spearman=None),
            "split": dict(
                daemons=2,
                planned_gib=7.1,
                metrics=split,
                usage_spearman={k: usage[k]["spearman_r"] for k in arc.TOKEN_LEGS},
            ),
        },
        arc_pre_plus_bf16_post_t4_only=proxy,
        mi210_arc_fixture=dict(p50_ms=hip["native"]["p50_ms"], vram=hip["gpu_vram"]),
        parity_vs_pytorch_fp32={
            k: {a: b for a, b in parity[k].items() if a != "rows"}
            for k in ("BF16_lora_v5", "Q4_K_M_lora_v5")
        },
        sources={
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                V5,
                HIP,
                LIVE,
                PARITY,
                S4 / "eval_receipt.json",
                S4 / "validation_calibration.json",
            )
        },
        notes=[
            "S1 C_BF16 raw replay matched compact suites. Serving budgets (-c 4096, ARC ~1.30 GiB) are requested estimates. S1 PyTorch timings and HIP parity fixtures are not daemon or end-to-end timings.",
            "Null means unavailable or inapplicable. S1 INT4 is not native Q4_K_M. v6 and v6.1 are different adapters. Five parity cases do not bound accuracy.",
            "T4 pre = gate, route, thinking. Split delegates post and adversarial TD-16, sensitivity and hardneg to Q4_K_M. TD-17/19 priority triage assigned to ARC.",
            "ARC sees S4 row_text only. TD-16 gate ignores the check question (proxy). TD-17 masks unknown. TD-19 uses calibrated unknown threshold. Sensitivity URE maps unknown to abstain, other mass to continue (proxy). Distribution metrics use probabilities before threshold.",
            "Hardneg is separate from S1. v5 adapted_calibrated Colab reference, zero unsafe inferred from 80/80. No inert controls. Usage is S4 val n=96, not T4.",
        ],
        decision=verdict(bf, split, delta),
    )
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    require(len(payload.encode()) < 500000, "receipt size")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(payload)
    print(report["decision"])


if __name__ == "__main__":
    verify()
    rows = inputs()
    finish(rows, *encode(rows))
