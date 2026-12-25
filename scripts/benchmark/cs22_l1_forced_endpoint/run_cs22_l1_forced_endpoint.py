"""CS-22.L1 forced endpoints. Run with the CS-22.V1-A1 Python environment."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import select
import subprocess
import sys
import tarfile
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR if (_SCRIPT_DIR / "cs22_l1_stream_worker").exists() else Path(os.environ.get("CS22_L1_ROOT", "/mnt/raid0/llm/tmp/cs22_l1"))
CORPUS = Path("/workspace/repos/epyc-inference-research/data/turn-taking-cs45-v1")
MANIFEST = CORPUS / "manifest/clips.jsonl"
ARCHIVE = CORPUS / "audio/synth/user.tar"
SILERO = CORPUS / "pins/silero_vad_v6.onnx"
PYTHON = Path("/mnt/raid0/llm/tmp/cs22_v1_a1/.venv/bin/python")
MODELS = Path("/mnt/raid0/llm/models")
STREAM = ROOT / "cs22_l1_stream_worker"
WHISPER = ROOT / "cs22_l1_whisper_worker"
PROTOCOL = "aa-forced-endpoint-v1"
TIMEOUT_MS = 15000
RATE = 16000
HOP = 512
DRAWS = 10000
CCDS = tuple(f"{n}-{n + 7}" for n in range(48, 96, 8))
VOXTRAL = "voxtral_4b_realtime_q8"
LITERATURE = {
    "tag": "literature_prior_only",
    "nemotron_3_5_q8": {
        "source": "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b",
        "published_chunk_labels_ms": [80, 160, 560, 1120],
    },
    "nemotron_en_q8": {
        "source": "https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b",
        "published_openasr_average_wer_by_chunk_ms": {"560": 0.0707, "1120": 0.0693},
    },
    VOXTRAL: {
        "source": "https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602",
        "published_default_delay_ms": 480,
    },
    "parakeet_tdt_v3_q8_offline": {
        "source": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
        "evaluation": "Published offline ASR benchmark",
    },
    "whisper_large_v3_turbo_offline": {
        "source": "https://huggingface.co/openai/whisper-large-v3-turbo",
        "evaluation": "Published offline ASR model reference",
    },
}


@dataclass(frozen=True)
class Setting:
    arm: str
    model: str
    mode: str
    chunk_label_ms: int | None
    algorithmic_delay_ms: int
    algorithmic_delay_assumption: str
    knob: int | None = None

    @property
    def key(self):
        return f"{self.arm}:{self.chunk_label_ms if self.chunk_label_ms is not None else 'offline'}"


def settings():
    rows = []
    nemotron = "nemotron-speech-streaming-en-0.6b"
    for arm, file, contexts in (
        ("nemotron_3_5_q8", "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf", (0, 3, 6, 13)),
        ("nemotron_en_q8", f"cs8-handy-computer--{nemotron}-gguf/{nemotron}-Q8_0.gguf",
         (0, 1, 6, 13)),
    ):
        for right in contexts:
            delay = (right + 1) * 80
            assumption = f"(R+1)*80 ms with trained R={right}"
            if right == 3:
                assumption += "; trained 320 ms setting, published grid lists R=1 / 160 ms"
            rows.append(Setting(arm, file, "stream_nemotron", delay, delay, assumption, right))
    for tokens in (6, 12):
        rows.append(Setting(
            VOXTRAL, "cs8-cstr--voxtral-mini-4b-realtime-GGUF/voxtral-mini-4b-realtime-q8_0.gguf",
            "stream_voxtral", tokens * 80, tokens * 80, f"{tokens} delay tokens at 80 ms/token",
            tokens,
        ))
    rows.extend((
        Setting("parakeet_tdt_v3_q8_offline",
                "handy-parakeet-tdt-0.6b-v3-gguf/parakeet-tdt-0.6b-v3-Q8_0.gguf",
                "offline_parakeet", None, 0, "Utterance-final flush starts at EOS"),
        Setting("whisper_large_v3_turbo_offline", "whisper-ggml/ggml-large-v3-turbo.bin",
                "offline_whisper", None, 0, "Utterance-final flush starts at EOS"),
    ))
    return rows


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt_json(data):
    def checked_integer(token):
        if 12 <= len(token.lstrip("-")) <= 19:
            raise ValueError("PII guard rejected a bare integer")
        return int(token)

    serialized = json.dumps(data, indent=2, allow_nan=False)
    json.loads(serialized, parse_int=checked_integer)
    return serialized + "\n"


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(receipt_json(data), encoding="utf-8")
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_rows():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    if Counter(row["split"] for row in rows) != {"selection": 116, "confirmation": 108}:
        raise ValueError("Unexpected frozen split counts")
    ids = [row["clip_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9-]+", key) for key in ids):
        raise ValueError("Invalid or duplicate clip ID")
    return rows


def prepare_audio(samples, user):
    import numpy as np

    start, end = user["trim"]
    if not 0 <= start < end <= len(samples):
        raise ValueError("Invalid user trim")
    segment = samples[start:end]
    if user["cut"] is not None:
        if not 0 < user["cut"] <= len(segment):
            raise ValueError("Invalid user cut")
        segment = segment[:user["cut"]]
    return np.pad(segment.astype(np.float32), (4800, 12800))


def last_speech_eos(probabilities, length):
    last = max((i + 1 for i, p in enumerate(probabilities) if p >= 0.5), default=0)
    return (min(last * HOP, length), True) if last else (length, False)


class Silero:
    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(SILERO), options,
                                            providers=["CPUExecutionProvider"])

    def eos(self, samples):
        import numpy as np

        audio = np.pad(samples, (64, -len(samples) % HOP))
        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = h.copy()
        probs = []
        for pos in range(0, len(samples), HOP):
            prob, h, c = self.session.run(
                ["speech_probs", "hn", "cn"],
                {"input": audio[None, pos:pos + HOP + 64], "h": h, "c": c},
            )
            probs.append(prob.item())
        return last_speech_eos(probs, len(samples))


def freeze_eos(rows, out, pins):
    import soundfile as sf

    table_path = out / "silero_eos.json"
    audio_path = out / "audio"
    if table_path.exists():
        table = load(table_path)
        if table["pins"] != pins or set(table["clips"]) != {row["clip_id"] for row in rows}:
            raise ValueError("Frozen EOS table does not match the corpus pins")
        for key, entry in table["clips"].items():
            if sha(audio_path / f"{key}.wav") != entry["wav_sha256"]:
                raise ValueError(f"Frozen audio hash mismatch for {key}")
        return table["clips"]

    audio_path.mkdir(exist_ok=True)
    records = {}
    endpoints = {}
    silero = Silero()
    with tarfile.open(ARCHIVE) as archive:
        for row in rows:
            user = row["user"]
            recording = user["recording_id"]
            if not re.fullmatch(r"rec-u-\d{4}", recording):
                raise ValueError("Unexpected CS-45 recording ID")
            if recording not in records:
                with archive.extractfile(f"{recording}.wav") as wav:
                    samples, rate = sf.read(io.BytesIO(wav.read()), dtype="float32")
                if rate != RATE or samples.ndim != 1:
                    raise ValueError("Unexpected CS-45 source audio format")
                records[recording] = samples
            audio = prepare_audio(records[recording], user)
            eos, detected = silero.eos(audio)
            key = row["clip_id"]
            wav = audio_path / f"{key}.wav"
            sf.write(wav, audio, RATE, subtype="FLOAT")
            endpoints[key] = {"eos_sample": eos, "silero_detected": detected,
                              "n_samples": len(audio), "wav_sha256": sha(wav)}
    save(table_path, {"protocol": PROTOCOL, "pins": pins, "threshold": 0.5,
                      "hop_samples": HOP, "clips": endpoints})
    return endpoints


def normalize(text):
    return "".join(char for char in text.lower()
                   if not unicodedata.category(char).startswith("P")).split()


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def score(row, result):
    reference = normalize(row["text"]["user_spoken"])
    spoken = normalize(result.get("text", ""))
    status = result.get("status", "error")
    if status == "ok" and not spoken:
        status = "missing_final"
    record = {"clip_id": row["clip_id"], "status": status, "ref_words": len(reference),
              "edits": edit_distance(reference, spoken) if status == "ok" else len(reference)}
    for metric in ("eos_to_final_ms", "eos_to_final_from_scheduled_ms",
                   "total_stream_ms", "behind_realtime_ms"):
        record[metric] = result.get(metric) if status == "ok" else None
    if status != "ok":
        record.update(eos_to_final_ms=TIMEOUT_MS, eos_to_final_from_scheduled_ms=TIMEOUT_MS)
    return record


def paired_samples(rows):
    import numpy as np

    return np.random.default_rng(22).integers(0, len(rows), size=(DRAWS, len(rows)))


def wer_draws(rows, draws, comparison=None):
    import numpy as np

    edits = np.array([row["edits"] for row in rows])
    words = np.array([row["ref_words"] for row in rows])
    if comparison is not None:
        if [(r["clip_id"], r["ref_words"]) for r in rows] != [
            (r["clip_id"], r["ref_words"]) for r in comparison
        ]:
            raise ValueError("Paired bootstrap requires aligned turns")
        edits -= np.array([row["edits"] for row in comparison])
    denominator = words[draws].sum(axis=1)
    return edits[draws].sum(axis=1)[denominator > 0] / denominator[denominator > 0]


def corpus_wer(rows):
    return sum(row["edits"] for row in rows) / sum(row["ref_words"] for row in rows)


def summarize(rows, draws):
    import numpy as np

    summary = {"turns": len(rows), "edits": sum(row["edits"] for row in rows),
               "ref_words": sum(row["ref_words"] for row in rows), "wer": corpus_wer(rows),
               "wer_ci95": np.quantile(wer_draws(rows, draws), [0.025, 0.975]).tolist(),
               "statuses": dict(Counter(row["status"] for row in rows))}
    for metric in ("eos_to_final_ms", "eos_to_final_from_scheduled_ms"):
        median, p95 = np.quantile([row[metric] for row in rows], [0.5, 0.95]).tolist()
        summary[metric] = {"median": median, "p95": p95}
    return summary


def choose(arms, results, draws):
    import numpy as np

    decisions = {}
    for arm in dict.fromkeys(setting.arm for setting in arms):
        candidates = sorted((s for s in arms if s.arm == arm),
                            key=lambda s: s.algorithmic_delay_ms)
        best = min(candidates, key=lambda s: corpus_wer(results[s.key]))
        intervals = {}
        for setting in candidates:
            delta = wer_draws(results[setting.key], draws, results[best.key])
            intervals[setting.key] = np.quantile(delta, [0.025, 0.975]).tolist()
        selected = next(s for s in candidates if intervals[s.key][0] <= 0 <= intervals[s.key][1])
        flag = False
        if selected.mode == "stream_nemotron":
            by_knob = {s.knob: corpus_wer(results[s.key]) for s in candidates}
            flag = by_knob[6] >= by_knob[0]
        decisions[arm] = {"selected": selected.key, "best_wer_setting": best.key,
                          "paired_wer_delta_ci95": intervals, "vendor_curve_flag": flag}
    return decisions


def thermal():
    readings = []
    for chip in Path("/sys/class/hwmon").glob("hwmon*"):
        if (chip / "name").read_text().strip() == "k10temp":
            readings.extend(int(p.read_text()) / 1000 for p in chip.glob("temp*_input"))
    if not readings or max(readings) > 75:
        raise RuntimeError(f"k10temp guard failed, readings in C: {readings}")
    return max(readings)


def cpu_dependencies(worker):
    dependencies = subprocess.check_output(["ldd", str(worker)], text=True)
    if "not found" in dependencies or re.search(
        r"lib\S*(hip|hsa|rocm|rocblas|cuda|cublas|vulkan|opencl|metal|sycl|gpu)",
        dependencies, re.IGNORECASE,
    ):
        raise RuntimeError(f"Unexpected dependencies for {worker.name}: {dependencies}")
    return [line.strip().split()[0] for line in dependencies.splitlines() if line.strip()]


class WorkerExited(RuntimeError):
    """The worker stopped before returning a protocol response."""


def receive(process, seconds):
    deadline = time.monotonic() + seconds
    data = bytearray()
    while True:
        thermal()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        ready, _, _ = select.select([process.stdout], [], [], min(remaining, 0.25))
        if not ready:
            continue
        chunk = os.read(process.stdout.fileno(), 65536)
        if not chunk:
            raise WorkerExited("Worker closed its protocol stream")
        data.extend(chunk)
        if data.endswith(b"\n"):
            return json.loads(data)


def run_setting(setting, rows, eos, out, cores, paced=True):
    threads = int(cores.split("-")[1]) - int(cores.split("-")[0]) + 1
    worker = WHISPER if setting.mode == "offline_whisper" else STREAM
    command = ["taskset", "-c", cores, str(worker), "--model", str(MODELS / setting.model),
               "--threads", str(threads)]
    streaming = setting.mode.startswith("stream_")
    if worker == STREAM:
        command += ["--mode", setting.mode, "--chunk-ms", "20",
                    "--paced", str(int(paced)), "--timeout-ms", str(TIMEOUT_MS)]
    if streaming:
        knob = "--att-right" if setting.mode == "stream_nemotron" else "--voxtral-delay"
        command += [knob, str(setting.knob)]
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1", OMP_NUM_THREADS=str(threads))
    process = None
    scored = []
    try:
        for row in rows:
            thermal()
            if process is None:
                process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE)
                try:
                    ready = receive(process, 120)
                except (WorkerExited, TimeoutError) as error:
                    raise WorkerExited(f"{setting.key} failed model load or warmup") from error
                if ready != {"ready": True}:
                    raise WorkerExited(f"{setting.key} failed its startup handshake")
            key = row["clip_id"]
            sample = eos[key]["eos_sample"]
            request = {"clip_id": key, "wav": str(out / "audio" / f"{key}.wav"),
                       "eos_sample": sample}
            try:
                process.stdin.write((json.dumps(request) + "\n").encode())
                process.stdin.flush()
                duration = sample / RATE if streaming and paced else 0
                # A paced feed can lag before the independent flush deadline starts.
                watchdog = duration + (2 if streaming else 1) * TIMEOUT_MS / 1000
                result = receive(process, watchdog)
                if result.get("clip_id") != key:
                    raise RuntimeError("Out-of-order worker response")
                if result.get("eos_to_final_ms", 0) > TIMEOUT_MS:
                    result = {"status": "timeout"}
            except (TimeoutError, WorkerExited, BrokenPipeError) as error:
                process.kill()
                process.communicate()
                process = None
                result = {"status": "timeout" if isinstance(error, TimeoutError) else "missing_final"}
            scored.append(score(row, result))
    finally:
        if process is not None:
            process.kill()
            process.communicate()
    return scored


def phase(arms, rows, eos, out, ccds):
    draws = paired_samples(rows)
    results, summaries, failures = {}, {}, {}
    for offset in range(0, len(arms), len(ccds)):
        batch = arms[offset:offset + len(ccds)]
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            jobs = {setting.key: executor.submit(run_setting, setting, rows, eos, out, cores)
                    for setting, cores in zip(batch, ccds)}
            for key, job in jobs.items():
                try:
                    results[key] = job.result()
                    summaries[key] = summarize(results[key], draws)
                except WorkerExited as error:
                    failures[key] = str(error)
    return results, summaries, draws, failures



def confirm(arms, rows, eos, out, metadata, decisions):
    """Checkpoint completed holdout settings so interruption never repeats them."""
    path = out / "confirmation_progress.json"
    provenance = {"metadata": metadata, "decisions": decisions, "ccds": list(CCDS[:1])}
    progress = load(path) if path.exists() else dict(provenance, turns={})
    if any(progress[key] != value for key, value in provenance.items()):
        raise RuntimeError("Confirmation checkpoint pins or selected settings changed")
    results = progress["turns"]
    draws = paired_samples(rows)
    summaries = {}
    for setting in arms:
        if setting.key not in results:
            results[setting.key] = run_setting(setting, rows, eos, out, CCDS[0])
            save(path, progress)
        summaries[setting.key] = summarize(results[setting.key], draws)
        summaries[setting.key]["vendor_curve_flag"] = decisions[setting.arm]["vendor_curve_flag"]
    return results, summaries

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("dry-run", "run-selection", "run-confirmation", "run-all", "smoke"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--selection-parallel-ccds", action="store_true")
    args = parser.parse_args()
    if args.selection_parallel_ccds and not (args.run_selection or args.run_all or args.dry_run):
        parser.error("--selection-parallel-ccds applies to selection only")

    out = ROOT / "cs22_l1_results"
    out.mkdir(exist_ok=True)
    with (ROOT / ".cs22_l1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, out)


def run(args, out):
    rows = manifest_rows()
    pins = {"manifest": sha(MANIFEST), "archive": sha(ARCHIVE), "silero_v6": sha(SILERO)}
    arms, models, plan = [], {}, []
    for setting in settings():
        model = MODELS / setting.model
        if setting.arm not in models:
            models[setting.arm] = sha(model) if model.is_file() else None
        available = models[setting.arm] is not None
        if not available and (setting.arm != VOXTRAL or not (args.dry_run or args.smoke)):
            raise FileNotFoundError(model)
        if available:
            arms.append(setting)
        plan.append(dict(asdict(setting), key=setting.key,
                         status="available" if available else "skipped_missing_model"))
    metadata = {
        "study": "CS-22.L1", "protocol": PROTOCOL, "pins": pins, "model_sha256": models,
        "workers": {w.name: {"sha256": sha(w), "libraries": cpu_dependencies(w)}
                    for w in (STREAM, WHISPER)},
        "settings": plan, "timeout_ms": TIMEOUT_MS, "chunk_ms": 20,
        "hip_visible_devices": "-1", "k10temp_limit_c": 75.0,
        "literature_priors": LITERATURE,
        "scheduled_eos_assumption": "Scheduled arrival of the last 20 ms feed",
        "paired_selection_rule": "Smallest delay with paired WER delta CI95 including zero",
    }
    thermal()
    eos = freeze_eos(rows, out, pins)
    metadata["frozen_eos_sha256"] = sha(out / "silero_eos.json")
    if args.dry_run:
        save(out / "dry_run.json", metadata)
        print(out / "dry_run.json")
        return

    selection = [r for r in rows if r["split"] == "selection"]
    if args.smoke:
        results, summaries = {}, {}
        picks = selection[:2]
        draws = paired_samples(picks)
        failures = {}
        for setting in arms:
            try:
                result = run_setting(setting, picks, eos, out, "28-31")
            except WorkerExited as error:
                failures[setting.key] = str(error)
                continue
            results[setting.key] = result
            summaries[setting.key] = summarize(result, draws)
        save(out / "smoke.json", dict(metadata, cores="28-31", turns=results,
                                           metrics=summaries, startup_failures=failures))
        print(out / "smoke.json")
        if failures or any(row["status"] != "ok" for result in results.values() for row in result):
            raise RuntimeError("At least one smoke clip had no usable final")
        return

    selection_path = out / "selection.json"
    confirmation_path = out / "confirmation.json"
    if (args.run_all or args.run_confirmation) and confirmation_path.exists():
        raise RuntimeError("Confirmation already recorded")
    if args.run_all or args.run_selection:
        ccds = CCDS if args.selection_parallel_ccds else CCDS[:1]
        results, summaries, draws, failures = phase(arms, selection, eos, out, ccds)
        succeeded_arms = [s for s in arms if s.key in results]
        selection_receipt = {"metadata": metadata, "ccds": ccds, "turns": results,
                             "metrics": summaries, "startup_failures": failures,
                             "decisions": choose(succeeded_arms, results, draws)}
        save(selection_path, selection_receipt)
        print(selection_path)
    if args.run_all or args.run_confirmation:
        selection_receipt = load(selection_path)
        if selection_receipt["metadata"] != metadata:
            raise RuntimeError("Selection receipt pins/settings differ from confirmation")
        decisions = selection_receipt["decisions"]
        selected = [s for s in arms if s.arm in decisions and s.key == decisions[s.arm]["selected"]]
        confirmation = [r for r in rows if r["split"] == "confirmation"]
        results, summaries = confirm(selected, confirmation, eos, out, metadata, decisions)
        ranking = sorted((s.key for s in selected if not decisions[s.arm]["vendor_curve_flag"]),
                         key=lambda key: (summaries[key]["wer"],
                                          summaries[key]["eos_to_final_ms"]["p95"], key))
        save(confirmation_path, {"metadata": metadata, "ccds": CCDS[:1], "decisions": decisions,
                                 "startup_failures": selection_receipt.get("startup_failures", {}),
                                 "turns": results, "metrics": summaries, "ranking": ranking})
        print(confirmation_path)


if __name__ == "__main__":
    if Path(sys.prefix) != PYTHON.parent.parent:
        os.execv(PYTHON, [str(PYTHON), "-B", __file__, *sys.argv[1:]])
    main()
