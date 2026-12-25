"""CS-22.T1 text-only end-of-turn experiment."""

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import wave
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from urllib import error, request

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR if (_SCRIPT_DIR / "cs47_ref").exists() else Path(os.environ.get("CS22_T1_ROOT", "/mnt/raid0/llm/tmp/cs22_t1"))
RAID = Path("/mnt/raid0/llm")
CORPUS = Path("/workspace/repos/epyc-inference-research/data/turn-taking-cs45-v1")
INPUTS = {
    "clips": CORPUS / "manifest/clips.jsonl",
    "pairs": CORPUS / "manifest/pairs.jsonl",
    "audio": CORPUS / "audio/synth/user.tar",
    "silero": ROOT / "cs47_ref/raw_silero.jsonl",
    "baseline": ROOT / "cs47_ref/results.json",
    "scorer": ROOT / "cs47_ref/score.py",
    "asr_worker": RAID / "tmp/cs22_l1/cs22_l1_stream_worker",
    "asr_model": RAID / "models/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf",
    "server": RAID / "kernels/builds/cpu-20261215-ds41f1214-v13.1.1/bin/llama-server",
    "llm_model": RAID / "models/Qwen3-1.7B-Q8_0.gguf",
}
RATE = 16000
DT = 512 / 16000
GATES = (0.3, 0.5)
THETAS = (*[i / 10 for i in range(1, 10)], "argmax")
SILENCE_GATES = (0.3, 0.5, 0.75, 1.0, 1.2)
LABELS = ("finished", "unfinished", "wait")
PROMPT = """Classify the user's speech at a pause using the preceding assistant utterance.
Use one word. finished means the user completed their thought or question and expects a reply.
unfinished means a mid-sentence or mid-clause pause or a brief backchannel while the floor is held.
wait means the user explicitly asked the assistant to stop, hold, or wait.
Assistant: "What do you need?"
User: "Could you send me the report?"
Label: finished
Assistant: "What do you need?"
User: "Could you send me the"
Label: unfinished
Assistant: "I'll start explaining."
User: "Hold on a moment."
Label: wait
Assistant: {assistant}
User: {transcript}
Label:"""
REQUEST = {"temperature": 0.0, "n_predict": 1, "n_probs": 20, "cache_prompt": True}
BOOT_DRAWS = 10_000
BOOT_SEED = 7


def silence_fires(probs, thr, start_s, stop_s):
    fires = []
    consecutive = 0
    in_speech = False
    last = 0.0
    for i, p in enumerate(probs):
        t = (i + 1) * DT
        if p >= thr:
            consecutive += 1
            if consecutive * DT >= start_s:
                in_speech = True
            if in_speech:
                last = t
        else:
            consecutive = 0
            if in_speech and t - last >= stop_s - 1e-9:
                fires.append(round(t, 4))
                in_speech = False
    return fires


def item(clip, fires):
    gold = clip["gold"]
    if fires is None:
        return {"status": "missing", "fires": None}
    fs = [x for x in fires if x >= gold["user_speech_start_s"]]
    if clip["label"] == "complete":
        eg = gold["eot_gold_s"]
        premature = [x for x in fs if x < eg]
        post = [x for x in fs if x >= eg]
        hit = bool(post) and not premature
        return {
            "status": "hit" if hit else ("premature" if premature else "miss"),
            "fires": fs,
            "lat": post[0] - eg if hit else None,
        }
    return {
        "status": "false_cut" if fs else "ok",
        "fires": fs,
        "lat": fs[0] - gold["user_speech_end_s"] if fs else None,
    }


def fraction(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def percentile(values, p):
    values = sorted(x for x in values if x is not None)
    if not values:
        return None
    rank = (len(values) - 1) * p / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def metrics(name, clips, pairs, items):
    groups = defaultdict(list)
    for cid, clip in clips.items():
        groups[clip["label"]].append(items[cid])
    cp, ic, bc = (groups[label] for label in ("complete", "incomplete", "backchannel"))
    lat = [row["lat"] for row in cp if row["status"] == "hit"]
    return {
        "config": name,
        "n_items": len(clips),
        "n_complete": len(cp),
        "n_incomplete": len(ic),
        "n_backchannel": len(bc),
        "n_missing": sum(r["status"] == "missing" for r in items.values()),
        "eot_recall": fraction(r["status"] == "hit" for r in cp),
        "eot_fpr": fraction(r["status"] == "false_cut" for r in ic),
        "int_fpr": fraction(r["status"] == "false_cut" for r in bc),
        "lat_p10": percentile(lat, 10),
        "lat_p50": percentile(lat, 50),
        "lat_p90": percentile(lat, 90),
        "n_hit": len(lat),
        "premature": sum(r["status"] == "premature" for r in cp),
        "pasr_item": fraction(
            items[c]["status"] == ("hit" if r["label"] == "complete" else "ok")
            for c, r in clips.items()
        ),
        "pasr_pair": fraction(
            items[a]["status"] == "hit" and items[b]["status"] == "ok"
            for a, b in pairs
            if a in clips
        ),
    }


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def load_inputs():
    rows = jsonl(INPUTS["clips"])
    clips = {row["clip_id"]: row for row in rows}
    pairs = [row["clips"] for row in jsonl(INPUTS["pairs"])]
    raw = jsonl(INPUTS["silero"])
    silero = {row["clip"]: row["probs"] for row in raw}
    counts = Counter(row["split"] for row in rows)
    if (
        len(clips) != len(rows)
        or len(raw) != len(silero)
        or clips.keys() != silero.keys()
        or counts != {"selection": 116, "confirmation": 108}
    ):
        raise ValueError("Frozen manifest and Silero coverage mismatch")
    if Counter(cid for pair in pairs for cid in pair) != Counter(clips.keys()) or any(
        clips[a]["split"] != clips[b]["split"] for a, b in pairs
    ):
        raise ValueError("Frozen pairs must partition clips within splits")
    baseline = json.loads(INPUTS["baseline"].read_text())
    return clips, pairs, silero, baseline


def candidates(clip, probs):
    pauses = defaultdict(list)
    for gate in GATES:
        for t in silence_fires(probs, 0.5, 0.1, gate):
            if t >= clip["gold"]["user_speech_start_s"]:
                pauses[t].append(gate)
    return sorted(pauses.items())


def segment(archive, clip):
    user, layout = clip["user"], clip["layout"]
    with (
        archive.extractfile(user["recording_id"] + ".wav") as source,
        wave.open(io.BytesIO(source.read())) as wav,
    ):
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            RATE,
            1,
            2,
        ):
            raise ValueError("Expected 16 kHz mono PCM16")
        start, end = user["trim"]
        if not 0 <= start < end <= wav.getnframes():
            raise ValueError("Invalid trim")
        wav.setpos(start)
        size = user["cut"] if user["cut"] is not None else end - start
        if not 0 < size <= end - start or size != layout["user_len"]:
            raise ValueError("Invalid cut or layout")
        pcm = wav.readframes(size)
    fade = min(user["fade"], size)
    if fade:
        tail = struct.unpack(f"<{fade}h", pcm[-2 * fade :])
        step = math.pi / max(1, fade - 1)
        faded = [
            round(x * (0.5 * (1 + math.cos(i * step)))) for i, x in enumerate(tail)
        ]
        pcm = pcm[: -2 * fade] + struct.pack(f"<{fade}h", *faded)
    onset = layout["user_onset"]
    trailing = layout["total"] - onset - size
    timeline = bytes(2 * onset) + pcm + bytes(2 * trailing)
    if hashlib.sha256(timeline).hexdigest() != clip["pcm"]["ch_sha256"][0]:
        raise ValueError(f"User PCM checksum mismatch for {clip['clip_id']}")
    return pcm


def prefix(pcm, layout, fire):
    onset = layout["user_onset"] / RATE
    heard = max(0, min(round((fire - onset) * RATE), layout["user_len"]))
    return bytes(2 * 4800) + pcm[: 2 * heard]


def normalize(token):
    token = token.strip().lower() if isinstance(token, str) else ""
    return token if token in LABELS else "malformed"


def parse_completion(response, wall_ms):
    raw = response.get("content")
    label = normalize(raw)
    mass = dict.fromkeys(LABELS, 0.0)
    positions = response.get("completion_probabilities") or []
    position = positions[0] if positions else {}
    variants = (
        position.get("probs")
        or position.get("top_probs")
        or position.get("top_logprobs")
        or []
    )
    for row in variants:
        label_variant = normalize(row.get("tok_str", row.get("token")))
        prob = row.get("prob")
        logprob = row.get("logprob")
        if prob is None and isinstance(logprob, (int, float)) and logprob <= 0:
            prob = math.exp(logprob)
        if label_variant in mass and isinstance(prob, (int, float)) and 0 <= prob <= 1:
            mass[label_variant] += prob
    total = sum(mass.values())
    timing = response.get("timings") or {}
    return {
        "raw_output": raw,
        "label": label,
        "p_finished": mass["finished"] / total if total else None,
        "malformed": label == "malformed" or not total,
        "prompt_tokens": timing.get("prompt_n"),
        "prompt_ms": timing.get("prompt_ms"),
        "predicted_ms": timing.get("predicted_ms"),
        "wall_ms": wall_ms,
    }


def score(name, clips, pairs, rows, gate, theta):
    by_clip = defaultdict(list)
    evaluated = [r for r in rows if r["clip"] in clips and gate in r["gates"]]
    for row in evaluated:
        p = row["p_finished"]
        end = (
            row["label"] == "finished"
            if theta == "argmax"
            else p is not None and p >= theta
        )
        if end and not row["malformed"]:
            by_clip[row["clip"]].append(row["t_decision_s"])
    items = {cid: item(c, sorted(by_clip[cid])) for cid, c in clips.items()}
    result = metrics(name, clips, pairs, items)
    wait_rows = defaultdict(list)
    for row in evaluated:
        if clips[row["clip"]]["label"] == "wait":
            wait_rows[row["clip"]].append(row)
    result.update(
        gate_s=gate,
        theta=theta,
        n_candidates=len(evaluated),
        malformed_count=sum(r["malformed"] for r in evaluated),
        wait_state_accuracy=fraction(
            bool(wait_rows[cid])
            and all(r["label"] == "wait" and not r["malformed"] for r in wait_rows[cid])
            for cid, clip in clips.items()
            if clip["label"] == "wait"
        ),
        pause_to_decision_ms={
            f"p{p}": percentile([r["pause_to_decision_ms"][gate] for r in evaluated], p)
            for p in (50, 95)
        },
        llm_prefill_ms={
            f"p{p}": percentile([r["prompt_ms"] for r in evaluated], p)
            for p in (50, 95)
        },
        llm_prompt_tokens=percentile([r["prompt_tokens"] for r in evaluated], 50),
    )
    return result, items


def selection_key(row):
    latency = row["lat_p50"] if row["lat_p50"] is not None else math.inf
    return row["eot_fpr"] - row["eot_recall"], latency


def match_silence(target, rows):
    def distance(row):
        lat, ref = target["lat_p50"], row["lat_p50"]
        latency_gap = (
            abs(lat - ref) if lat is not None and ref is not None else math.inf
        )
        return latency_gap, abs(target["eot_recall"] - row["eot_recall"]), row["gate_s"]

    return min(rows, key=distance)


def bootstrap(clips, arm, base, label, status, draws=BOOT_DRAWS, seed=BOOT_SEED):
    clusters = defaultdict(list)
    for cid, clip in clips.items():
        if clip["label"] == label:
            clusters[clip["dialogue_id"]].append(
                int(arm[cid]["status"] == status) - int(base[cid]["status"] == status)
            )
    groups = [(sum(ds), len(ds)) for ds in clusters.values()]
    if not groups:
        return {"delta": None, "ci95": None}
    rnd = random.Random(seed)
    samples = []
    for _ in range(draws):
        sampled = rnd.choices(groups, k=len(groups))
        samples.append(sum(d for d, _ in sampled) / sum(n for _, n in sampled))
    return {
        "delta": sum(d for d, _ in groups) / sum(n for _, n in groups),
        "ci95": [percentile(samples, p) for p in (2.5, 97.5)],
    }


def silence_rows(baseline, clips, pairs, silero):
    refs, items = {}, {}
    for gate in SILENCE_GATES:
        name = f"silero_silence_T{gate}"
        items[name] = {
            cid: item(c, silence_fires(silero[cid], 0.5, 0.1, gate))
            for cid, c in clips.items()
        }
        exact = metrics(name, clips, pairs, items[name])
        if name in baseline["confirmation"]:
            published = baseline["confirmation"][name]
            if any(
                not math.isclose(value, published[key], abs_tol=1e-12)
                for key, value in exact.items()
                if isinstance(value, (int, float))
            ):
                raise ValueError(f"CS-47 metric mismatch for {name}")
            refs[name] = dict(published, source="published_cs47")
        else:
            refs[name] = dict(exact, source="recomputed_cs47", gate_s=gate)
    return refs, items


def thermal():
    readings = [
        int(sensor.read_text()) / 1000
        for chip in sorted(Path("/sys/class/hwmon").glob("hwmon*"))
        if (chip / "name").read_text().strip() == "k10temp"
        for sensor in chip.glob("temp*_input")
    ]
    if not readings or max(readings) > 75:
        raise RuntimeError(f"k10temp guard failed, readings in C: {readings}")
    return max(readings)


def cpu_dependencies(path):
    listing = subprocess.check_output(["ldd", str(path)], text=True)
    names = [line.split()[0] for line in listing.splitlines() if line.strip()]
    if (
        not names
        or "not found" in listing
        or any(
            re.search(
                r"lib\S*(?:hip|hsa|rocm|rocblas|cuda|cublas|vulkan|opencl|metal|sycl|gpu)",
                name,
                re.IGNORECASE,
            )
            for name in names
        )
    ):
        raise RuntimeError(f"Unexpected dependencies for {path.name}: {listing}")
    return names


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: clean(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(val) for val in value]
    return value


@contextmanager
def child(command, env, **pipes):
    proc = subprocess.Popen(command, env=env, start_new_session=True, **pipes)
    try:
        yield proc
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()


def receive(proc, timeout):
    if not select.select([proc.stdout], [], [], timeout)[0]:
        raise TimeoutError("Nemotron protocol timed out")
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Nemotron worker exited")
    return json.loads(line)


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    message = request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with request.build_opener(request.ProxyHandler({})).open(
        message, timeout=timeout
    ) as response:
        return json.load(response)


def wait_server(proc, url):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        thermal()
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {proc.returncode}")
        try:
            if http_json(url + "/health", timeout=1).get("status") == "ok":
                return
        except (OSError, error.URLError):
            pass
        time.sleep(0.25)
    raise TimeoutError("llama-server failed health check")


def candidate_rows(clips, plan, archive, pcm_path, worker, url):
    rows = []
    for cid, clip in clips.items():
        pcm = segment(archive, clip)
        for fire, gates in plan[cid]:
            temperature = thermal()
            data = prefix(pcm, clip["layout"], fire)
            with wave.open(str(pcm_path), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(data)
            query = {"clip_id": cid, "wav": str(pcm_path), "eos_sample": len(data) // 2}
            worker.stdin.write((json.dumps(query) + "\n").encode())
            worker.stdin.flush()
            decoded = receive(worker, 45)
            if decoded.get("status") != "ok" or decoded.get("clip_id") != cid:
                raise RuntimeError(f"ASR failed for {cid} at {fire}: {decoded}")
            transcript = decoded["text"]
            prompt = PROMPT.format(
                assistant=json.dumps(clip["text"]["assistant"], ensure_ascii=False),
                transcript=json.dumps(transcript, ensure_ascii=False),
            )
            thermal()
            start = time.perf_counter()
            try:
                response = http_json(url + "/completion", dict(REQUEST, prompt=prompt))
                failure = None
            except (OSError, ValueError) as exc:
                response, failure = {}, str(exc)
            timing = parse_completion(response, (time.perf_counter() - start) * 1000)
            decision = fire + timing["wall_ms"] / 1000
            gold = clip["gold"]["eot_gold_s"]
            rows.append(
                dict(
                    clip=cid,
                    split=clip["split"],
                    t_fire_s=fire,
                    t_decision_s=decision,
                    gates=gates,
                    transcript=transcript,
                    asr_prefix_samples=len(data) // 2 - 4800,
                    asr_total_stream_ms=decoded.get("total_stream_ms"),
                    temperature_c=temperature,
                    pause_to_decision_ms={
                        g: (decision - (fire - g)) * 1000 for g in gates
                    },
                    eot_latency_s=decision - gold if gold is not None else None,
                    completion_error=failure,
                    **timing,
                )
            )
            thermal()
    return rows


def benchmark(clips, pairs, silero, baseline, run):
    selection = {
        cid: clip for cid, clip in clips.items() if clip["split"] == "selection"
    }
    confirmation = {
        cid: clip for cid, clip in clips.items() if clip["split"] == "confirmation"
    }
    sel_rows = run(selection)
    sweep = [
        score(f"text_eot_{gate}_{theta}", selection, pairs, sel_rows, gate, theta)[0]
        for gate in GATES
        for theta in THETAS
    ]
    chosen = min(sweep, key=selection_key)
    silence_name = match_silence(
        chosen, [baseline["selection"][f"silero_silence_T{g}"] for g in SILENCE_GATES]
    )["config"]
    conf_rows = run(confirmation)
    arm, arm_items = score(
        chosen["config"],
        confirmation,
        pairs,
        conf_rows,
        chosen["gate_s"],
        chosen["theta"],
    )
    refs, baseline_items = silence_rows(baseline, confirmation, pairs, silero)
    for name, row in baseline["confirmation"].items():
        if name.startswith(("smartturn_v3.2", "parakeet_eou")):
            refs[name] = dict(row, source="published_cs47")
    base_items = baseline_items[silence_name]
    fpr = bootstrap(confirmation, arm_items, base_items, "incomplete", "false_cut")
    recall = bootstrap(confirmation, arm_items, base_items, "complete", "hit")
    return {
        "selection": sweep,
        "chosen": chosen,
        "confirmation": {arm["config"]: arm, **refs},
        "matched_silence": silence_name,
        "bootstrap": {
            "draws": BOOT_DRAWS,
            "seed": BOOT_SEED,
            "eot_fpr": fpr,
            "eot_recall": recall,
        },
        "decision": (
            "PASS_SYNTHETIC_RANKING_AWAITING_CS4_HUMAN"
            if fpr["ci95"] and fpr["ci95"][1] < 0
            else "REJECTED"
        ),
        "advancement": "Shadow advancement requires the human-recorded CS-4 stratum under CS-47.",
        "candidates": sel_rows + conf_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "smoke", "run-all"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--cpus", help="Linux CPU list")
    parser.add_argument("--port", type=int, default=18470)
    args = parser.parse_args()
    cpus = args.cpus or ("28-31" if args.smoke else "48-55")
    if not re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", cpus):
        parser.error("invalid --cpus")
    cores = set()
    for part in cpus.split(","):
        first, _, last = part.partition("-")
        cores.update(range(int(first), int(last or first) + 1))
    if not cores or not 1024 <= args.port <= 65535:
        parser.error("empty CPU set or port outside 1024–65535")
    threads = len(cores)
    clips, pairs, silero, baseline = load_inputs()
    plan = {cid: candidates(clip, silero[cid]) for cid, clip in clips.items()}
    affinity = ["nice", "-n", "19", "taskset", "-c", cpus]
    server_cmd = affinity + [
        str(INPUTS["server"]),
        "--model",
        str(INPUTS["llm_model"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--ctx-size",
        "2048",
        "--n-predict",
        "1",
        "--threads",
        str(threads),
        "--parallel",
        "1",
        "--n-gpu-layers",
        "0",
    ]
    worker_cmd = affinity + [
        str(INPUTS["asr_worker"]),
        "--model",
        str(INPUTS["asr_model"]),
        "--mode",
        "stream_nemotron",
        "--att-right",
        "13",
        "--paced",
        "0",
        "--threads",
        str(threads),
    ]
    receipt = {
        "experiment": "CS-22.T1",
        "mode": "dry-run" if args.dry_run else ("smoke" if args.smoke else "run-all"),
        "inputs": {
            name: {"path": str(path), "sha256": sha(path)}
            for name, path in INPUTS.items()
        },
        "dependencies": {
            name: cpu_dependencies(INPUTS[name]) for name in ("server", "asr_worker")
        },
        "prompt_template_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "completion_parameters": REQUEST,
        "server_command": server_cmd,
        "worker_command": worker_cmd,
        "cpus": cpus,
        "threads": threads,
        "port": args.port,
        "hip_visible_devices": "-1",
        "thermal_limit_c": 75,
        "split_counts": dict(Counter(c["split"] for c in clips.values())),
        "planned_candidates": sum(map(len, plan.values())),
        "gates_s": GATES,
        "thresholds": THETAS,
        "transcript_kind": "prefix_finalized_by_frozen_worker",
        "selection_policy": "maximize Youden J, then lower median hit latency, then grid order",
        "matching_policy": "selection median hit latency, then recall distance, then lower gate",
        "wait_policy": "all candidates on a wait clip must classify as wait; no candidates is wrong",
    }
    if not args.dry_run:
        with socket.socket() as binding:
            binding.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            binding.bind(("127.0.0.1", args.port))
        env = dict(os.environ, HIP_VISIBLE_DEVICES="-1", OMP_NUM_THREADS=str(threads))
        url = f"http://127.0.0.1:{args.port}"
        thermal()
        with (
            tempfile.TemporaryDirectory(dir=ROOT) as temp,
            tarfile.open(INPUTS["audio"]) as archive,
        ):
            pcm_path = Path(temp) / "prefix.wav"
            with (
                child(server_cmd, env, stdout=sys.stderr) as server,
                child(
                    worker_cmd,
                    env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                ) as worker,
            ):
                wait_server(server, url)
                if receive(worker, 180) != {"ready": True}:
                    raise RuntimeError("Nemotron worker failed handshake")

                def run(subset):
                    return candidate_rows(subset, plan, archive, pcm_path, worker, url)

                if args.smoke:
                    subset = dict(
                        [
                            (cid, clip)
                            for cid, clip in clips.items()
                            if clip["split"] == "selection" and plan[cid]
                        ][:2]
                    )
                    rows = run(subset)
                    if (
                        len(subset) != 2
                        or {r["clip"] for r in rows if not r["malformed"]}
                        != subset.keys()
                    ):
                        raise RuntimeError(
                            "Smoke requires a valid LLM response on each of two clips"
                        )
                    receipt["candidates"] = rows
                    receipt["clips"] = list(subset)
                else:
                    receipt.update(benchmark(clips, pairs, silero, baseline, run))
    print(json.dumps(clean(receipt), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
