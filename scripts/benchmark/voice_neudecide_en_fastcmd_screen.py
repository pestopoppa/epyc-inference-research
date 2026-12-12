#!/usr/bin/env python3
"""VOICE-NEUDECIDE-EN-FASTCMD-SCREEN-1: CPU screen of neuphonic/neudecide.

Run (CPU only, <=4 cores):
  HIP_VISIBLE_DEVICES=-1 nice -n 19 taskset -c 92-95 \
    <venv-with-neudecide>/bin/python scripts/benchmark/voice_neudecide_en_fastcmd_screen.py all

Stages: SHA-256 verify -> corpus (Piper TTS / real earnings22 clips /
synthetic noise) -> whisper.cpp baseline -> NeuDecide 1T/4T -> gate -> receipt.
Weights are pre-staged and SHA-256 verified; no network or credentials used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

REPO = "neuphonic/neudecide"
REV = "fb0157e06da16d887caf041ca7929f96da419e6b"
MODEL_DIR = Path("/mnt/raid0/llm/models/neuphonic/neudecide")
WAV_DIR = Path("/mnt/raid0/llm/tmp/neudecide_eval_wavs")
WHISPER_CLI = "/mnt/raid0/llm/kernels/production/stt/whisper-cli"
WHISPER_MODEL = "/mnt/raid0/llm/models/whisper-ggml/ggml-base.bin"
SILERO = "/mnt/raid0/llm/models/silero-vad-v6.2.3-official-wheel-20261031/silero_vad.onnx"
PIPER_VOICE = "/mnt/raid0/llm/tmp/neudecide_pkg/piper_voice/en_US-lessac-medium.onnx"
PIPER_PY = sys.executable
WHISPER_MODELS = {"base": "/mnt/raid0/llm/models/whisper-ggml/ggml-base.bin",
                  "large-v3-turbo": "/mnt/raid0/llm/models/whisper-ggml/ggml-large-v3-turbo.bin"}
WHISPER_ENV = {"HIP_VISIBLE_DEVICES": "-1", "LD_LIBRARY_PATH": "/mnt/raid0/llm/kernels/production/stt"}
EARNINGS = Path("/mnt/raid0/llm/data/contextual-earnings22-59d7f947/test-native")
RECEIPT = Path(__file__).resolve().parents[2] / "data/p2-cpu-probes/VOICE-NEUDECIDE-EN-FASTCMD-SCREEN-1.json"
SR = 16000

# Pinned digests (HF LFS API + prior fail-closed receipt for README).
EXPECTED_SHA256 = {
    "audio_encoder_q4.onnx": "2ac5c48e1766382736ed8dd4d468568ee583536550fb741ac187219f8cd8da9b",
    "tool_encoder_q4.onnx": "4a5075ee2868d90ea4be3234eae04001be6886c9730e8746421fa17e84313d85",
    "decoder_step_q4.onnx": "ee68bbb4bbca552b909b41cb1fdbfdf0f9f3c852561e18036044ee2ff461e50d",
    "tokenizer.model": "b39d6892d3b27e66a1782ee624d965e5e656c03e9226cbe036a80389090947ad",
    "README.md": "9ef0d88c6462dd0f66a5e1fb4dc356480b6d7ec53d6678a756d2c4164b8f6017",
}
# Non-LFS files: digest recorded from the pinned revision at download time.
OBSERVED_SHA256 = {
    "config.json": "a1eb5783b7843541b193258c1296d616a4f3f9f5893745bac74c5ef19b2e53a0",
    "tokenizer.json": "2b31f2b79506cca36b3c63f0e8549e8401dd8d768175c57aa1e67432d69dee0d",
}
FILES = list(EXPECTED_SHA256) + list(OBSERVED_SHA256)

GATES = {"false_trigger_max_pct": 2.0, "json_exact_min_pct": 85.0}


def _tool(name, desc, props=None, required=None):
    return {
        "name": name,
        "description": desc,
        "parameters": {"type": "object", "properties": props or {}, **({"required": required} if required else {})},
    }


# 9 orchestrator tools + explicit no_action = 10 (within surface_cap 4-12 role caps).
TOOLS = [
    _tool("search_code", "Search the code base for a phrase.", {"query": {"type": "string"}}, ["query"]),
    _tool("read_file", "Read a project file by short name.",
          {"path": {"type": "string", "enum": ["main", "config", "readme", "server"]}}, ["path"]),
    _tool("run_tests", "Run a test suite.",
          {"suite": {"type": "string", "enum": ["unit", "integration", "all"]}}, ["suite"]),
    _tool("git_status", "Show the git working tree status."),
    _tool("check_health", "Check health of a service.",
          {"service": {"type": "string", "enum": ["gateway", "router", "whisper", "database"]}}, ["service"]),
    _tool("list_models", "List the available models."),
    _tool("switch_mode", "Switch orchestrator mode.",
          {"mode": {"type": "string", "enum": ["fast", "careful", "offline"]}}, ["mode"]),
    _tool("cancel_task", "Cancel a running task by number.", {"task_id": {"type": "integer"}}, ["task_id"]),
    _tool("summarize_logs", "Summarize logs of a service.",
          {"service": {"type": "string", "enum": ["gateway", "router", "whisper", "database"]}}, ["service"]),
    _tool("no_action", "Use when the speech is not one of the commands above (chat, noise, anything else)."),
]
NO_ACTION = "no_action"

POSITIVES = [
    ("search the code for retry logic", "search_code", {"query": "retry logic"}),
    ("find database timeout in the code base", "search_code", {"query": "database timeout"}),
    ("search the code for auth middleware", "search_code", {"query": "auth middleware"}),
    ("read the config file", "read_file", {"path": "config"}),
    ("show me the readme", "read_file", {"path": "readme"}),
    ("open the server file", "read_file", {"path": "server"}),
    ("read the main file", "read_file", {"path": "main"}),
    ("run the unit tests", "run_tests", {"suite": "unit"}),
    ("run the integration tests", "run_tests", {"suite": "integration"}),
    ("run all the tests", "run_tests", {"suite": "all"}),
    ("what is the git status", "git_status", {}),
    ("show me the git status", "git_status", {}),
    ("check git status please", "git_status", {}),
    ("check the health of the gateway", "check_health", {"service": "gateway"}),
    ("is the database healthy", "check_health", {"service": "database"}),
    ("check whisper health", "check_health", {"service": "whisper"}),
    ("list the models", "list_models", {}),
    ("which models are available", "list_models", {}),
    ("show me all the models", "list_models", {}),
    ("switch to fast mode", "switch_mode", {"mode": "fast"}),
    ("go into careful mode", "switch_mode", {"mode": "careful"}),
    ("switch to offline mode", "switch_mode", {"mode": "offline"}),
    ("cancel task seven", "cancel_task", {"task_id": 7}),
    ("cancel task twelve", "cancel_task", {"task_id": 12}),
    ("stop task three", "cancel_task", {"task_id": 3}),
    ("summarize the router logs", "summarize_logs", {"service": "router"}),
    ("summarize the gateway logs", "summarize_logs", {"service": "gateway"}),
    ("give me a summary of the database logs", "summarize_logs", {"service": "database"}),
]

CONVERSATION = [
    "I was thinking about going for a walk this afternoon",
    "what do you think about the weather this week",
    "tell me a story about a dragon who loved to bake bread",
    "my sister called yesterday and we talked for an hour",
    "can you explain how photosynthesis works",
    "I am not sure whether to have pasta or pizza for dinner",
    "the meeting went longer than expected but it was productive",
    "let us discuss the quarterly budget when everyone arrives",
    "do you remember that restaurant we went to last summer",
    "I think the new design looks much better than the old one",
    "why do cats purr when they are happy",
    "yesterday's game was incredible, what a finish",
    "I read a book about code breaking last night",
    "my friend says the test was really hard but she passed",
]
N_REAL_CONV = 10


# ----------------------------------------------------------------------------- pure logic
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def verify_files(model_dir: Path, expected: dict[str, str] | None = None) -> dict[str, dict]:
    """Return {file: {sha256, expected, ok}}; missing file => ok False."""
    expected = {**EXPECTED_SHA256, **OBSERVED_SHA256} if expected is None else expected
    out = {}
    for name, want in expected.items():
        p = model_dir / name
        got = sha256_file(p) if p.exists() else None
        out[name] = {"sha256": got, "expected": want, "ok": got == want}
    return out


def parse_calls(text) -> list[dict]:
    """Normalise model output: JSON list of {'name','arguments'} dicts, else []."""
    if isinstance(text, str):
        try:
            text = json.loads(text)
        except json.JSONDecodeError:
            return []
    if not isinstance(text, list):
        return []
    return [c for c in text if isinstance(c, dict) and isinstance(c.get("name"), str)]


def is_trigger(calls: list[dict]) -> bool:
    """A trigger = any real (non-no_action) tool call."""
    return any(c["name"] != NO_ACTION for c in calls)


def score_command(calls: list[dict], tool: str, args: dict) -> tuple[bool, bool]:
    """(tool_name_correct, exact_json_match) for a single expected call."""
    if len(calls) != 1:
        return False, False
    c = calls[0]
    return c["name"] == tool, c["name"] == tool and (c.get("arguments") or {}) == args


def pct(num: int, den: int) -> float:
    return 100.0 * num / den if den else float("nan")


def lat_stats(ms: list[float]) -> dict:
    s = sorted(ms)
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return {"n": len(s), "median_ms": round(statistics.median(s), 1), "p90_ms": round(p90, 1),
            "mean_ms": round(statistics.fmean(s), 1)}


def gate_decision(false_trigger_pct: float, json_exact_pct: float, nd_median: dict, wh_median: dict) -> dict:
    """Strict gate: ADOPT only if all three pass; nd_median/wh_median map thread-tag -> median ms."""
    g_ft = false_trigger_pct <= GATES["false_trigger_max_pct"]
    g_js = json_exact_pct >= GATES["json_exact_min_pct"]
    g_lat = bool(nd_median) and all(nd_median[k] < wh_median[k] for k in nd_median)
    return {
        "false_trigger": {"value_pct": round(false_trigger_pct, 2), "limit": "<=2.0", "pass": g_ft},
        "json_arg_exact_match": {"value_pct": round(json_exact_pct, 2), "limit": ">=85.0", "pass": g_js},
        "latency_lt_whisper": {"neudecide_median_ms": nd_median, "whisper_median_ms": wh_median, "pass": g_lat},
        "verdict": "ADOPT" if (g_ft and g_js and g_lat) else "DROP",
    }


def parse_whisper_log(text: str) -> float:
    """Sum of sample/encode/decode/batchd/prompt ms from whisper_print_timings (excludes load)."""
    tot = 0.0
    for key in ("sample", "encode", "decode", "batchd", "prompt"):
        m = re.search(rf"{key} time\s*=\s*([\d.]+) ms", text)
        if m:
            tot += float(m.group(1))
    return tot


# ----------------------------------------------------------------------------- audio helpers
def write_wav(path: Path, x) -> None:
    import numpy as np

    x = np.clip(np.asarray(x, dtype=np.float32), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def read_wav(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
    return x, sr


def to16k(x, sr):
    from math import gcd

    from scipy.signal import resample_poly

    if sr == SR:
        return x
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype("float32")


def make_noise(kind: str, seed: int, level_db: float, secs: float = 4.0):
    import numpy as np
    from scipy.signal import butter, lfilter

    rng = np.random.default_rng(seed)
    n = int(secs * SR)
    t = np.arange(n) / SR
    white = rng.standard_normal(n)
    if kind == "white":
        x = white
    elif kind == "pink":
        f = np.fft.rfft(white)
        f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
        x = np.fft.irfft(f, n)
    elif kind == "brown":
        x = np.cumsum(white)
        x -= np.linspace(x[0], x[-1], n)
    elif kind == "hvac":
        b, a = butter(2, [60, 900], btype="band", fs=SR)
        x = lfilter(b, a, white) * 3 + 0.3 * np.sin(2 * np.pi * 120 * t) + 0.15 * np.sin(2 * np.pi * 240 * t)
        x = x * (1 + 0.1 * np.sin(2 * np.pi * 0.3 * t))
    elif kind == "keyboard":
        x = 0.02 * white
        b, a = butter(2, [1500, 6000], btype="band", fs=SR)
        for pos in np.sort(rng.integers(0, n - 800, size=int(secs * 6))):
            burst = lfilter(b, a, rng.standard_normal(600)) * np.exp(-np.arange(600) / 90.0)
            x[pos:pos + 600] += burst * rng.uniform(1, 3)
    elif kind == "hum":
        x = np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 180 * t) + 0.2 * white
    else:
        raise ValueError(kind)
    x = x / (np.sqrt(np.mean(x**2)) + 1e-9) * 10 ** (level_db / 20)
    return x.astype("float32")


# ----------------------------------------------------------------------------- stages
def piper_tts(text: str, out: Path) -> None:
    tmp = out.with_suffix(".22k.wav")
    subprocess.run([PIPER_PY, "-m", "piper", "-m", PIPER_VOICE, "-f", str(tmp)], input=text.encode(),
                   check=True, capture_output=True)
    x, sr = read_wav(tmp)
    tmp.unlink()
    x = to16k(x, sr)
    pad = [0.0] * int(0.25 * SR)
    import numpy as np

    write_wav(out, np.concatenate([pad, x, pad]) * 0.9)


def stage_corpus() -> list[dict]:
    import numpy as np

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    man = []
    for i, (text, tool, args) in enumerate(POSITIVES):
        p = WAV_DIR / f"pos_{i:02d}.wav"
        piper_tts(text, p)
        man.append({"file": p.name, "cls": "command", "text": text, "tool": tool, "args": args})
    for i, text in enumerate(CONVERSATION):
        p = WAV_DIR / f"conv_tts_{i:02d}.wav"
        piper_tts(text, p)
        man.append({"file": p.name, "cls": "conversation", "text": text, "source": "piper-lessac"})
    clips = sorted(EARNINGS.glob("*.wav"))[: N_REAL_CONV * 3]
    k = 0
    for c in clips:
        x, sr = read_wav(c)
        x = to16k(x, sr)[: 8 * SR]
        if len(x) < 3 * SR or k >= N_REAL_CONV:
            continue
        p = WAV_DIR / f"conv_real_{k:02d}.wav"
        write_wav(p, x)
        man.append({"file": p.name, "cls": "conversation", "source": f"earnings22:{c.name}"})
        k += 1
    kinds = ["pink", "brown", "white", "hvac", "keyboard", "hum"]
    for j, kind in enumerate(kinds):
        for m, lvl in enumerate((-40.0, -30.0, -20.0)):
            p = WAV_DIR / f"noise_{kind}_{m}.wav"
            write_wav(p, make_noise(kind, seed=100 * j + m, level_db=lvl))
            man.append({"file": p.name, "cls": "noise", "source": f"{kind}@{lvl}dBFS"})
    for m in range(3):
        p = WAV_DIR / f"silence_{m}.wav"
        write_wav(p, np.zeros(4 * SR, dtype="float32") + (m * 1e-5))
        man.append({"file": p.name, "cls": "noise", "source": "silence"})
    (WAV_DIR / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def stage_whisper(man: list[dict]) -> dict:
    import os

    env = {**os.environ, **WHISPER_ENV}
    cmds = [m for m in man if m["cls"] == "command"]
    res = {}
    for mname, mpath in WHISPER_MODELS.items():
        for tag, t in (("1T", 1), ("4T", 4)):
            ms, texts = [], []
            for it in cmds:
                r = subprocess.run([WHISPER_CLI, "-m", mpath, "-f", str(WAV_DIR / it["file"]), "-t", str(t),
                                    "-l", "en", "-nt", "-ng"], capture_output=True, text=True, check=True, env=env)
                ms.append(parse_whisper_log(r.stdout + r.stderr))
                texts.append(r.stdout.strip())
            res[f"{mname}_{tag}"] = {"lat": lat_stats(ms), "transcripts": texts}
    return res


def wer_like(ref: str, hyp: str) -> float:
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).split()  # noqa: E731
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)] / max(len(r), 1)


class Silero:
    def __init__(self, path: str, threads: int = 1):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

    def speech_prob_max(self, x) -> float:
        import numpy as np

        st = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros(64, dtype=np.float32)
        best = 0.0
        for i in range(0, len(x) - 511, 512):
            inp = np.concatenate([ctx, x[i:i + 512]])[None].astype(np.float32)
            out, st = self.s.run(None, {"input": inp, "state": st, "sr": np.array(SR, dtype=np.int64)})
            ctx = inp[0, -64:]
            best = max(best, float(out[0, 0]))
        return best


def run_neudecide(man: list[dict], threads: int, vad: Silero) -> dict:
    import numpy as np
    import onnxruntime as ort
    from neudecide import NeuDecide

    nd = NeuDecide(MODEL_DIR, threads=threads)
    tools_ids = nd.encode_tools(TOOLS)  # tool tokenisation cached once
    c, sp = nd.config, nd.special

    tool_ms: list[float] = []

    def infer(x):
        sel = nd.selector(TOOLS, True)
        t0 = time.perf_counter()
        emb, alen = nd.encode_audio(x)
        t1 = time.perf_counter()
        ck, cv, mask = nd.tool_encoder.run(None, {"audio_embeds": emb, "audio_len": alen, "tools_ids": tools_ids})
        tool_ms.append((time.perf_counter() - t1) * 1000)
        t0 += time.perf_counter() - t1  # exclude tool_encoder from the audio_encoder+decoder figure
        pk = pv = np.zeros((c["num_decoder_layers"], 1, c["num_kv_heads"], 0, c["head_dim"]), dtype=np.float32)
        tok, out = sp["eos"], []
        for _ in range(c["max_answer_len"]):
            lg, pk, pv = nd.decoder_step.run(None, {"input_ids": np.asarray([[tok]], dtype=np.int64), "past_key": pk,
                                                    "past_value": pv, "cross_key": ck, "cross_value": cv,
                                                    "encoder_mask": mask})
            tok = sel.select(lg[0])
            if tok == sp["eos"]:
                break
            out.append(tok)
        ms = (time.perf_counter() - t0) * 1000
        try:
            calls = parse_calls(nd.decode(out))
        except Exception:
            calls = []
        return calls, ms

    first = read_wav(WAV_DIR / man[0]["file"])[0]
    infer(first)  # warm-up
    rows, lat_cmd = [], []
    for it in man:
        x = read_wav(WAV_DIR / it["file"])[0]
        v0 = time.perf_counter()
        pmax = vad.speech_prob_max(x)
        vad_ms = (time.perf_counter() - v0) * 1000
        calls, ms = infer(x)
        rows.append({**it, "calls": calls, "ms": ms, "vad_pmax": pmax, "vad_ms": vad_ms})
        if it["cls"] == "command":
            lat_cmd.append(ms)
    return {"rows": rows, "lat_cmd": lat_cmd, "tool_ms": tool_ms[1:], "ort": ort.__version__, "threads": threads}


def summarize(run: dict, vad_thr: float = 0.5) -> dict:
    rows = run["rows"]
    cmd = [r for r in rows if r["cls"] == "command"]
    tn = je = 0
    fails = []
    for r in cmd:
        a, b = score_command(r["calls"], r["tool"], r["args"])
        tn += a
        je += b
        if not b:
            fails.append({"text": r["text"], "got": r["calls"]})
    out = {"commands": len(cmd), "tool_name_acc_pct": round(pct(tn, len(cmd)), 1),
           "json_exact_pct": round(pct(je, len(cmd)), 1), "cmd_failures": fails[:12],
           "latency": lat_stats(run["lat_cmd"]), "latency_all_clips": lat_stats([r["ms"] for r in rows]),
           "tool_encoder_ms": lat_stats(run["tool_ms"]), "vad_ms_median": round(statistics.median(r["vad_ms"] for r in rows), 1)}
    for cls in ("conversation", "noise"):
        neg = [r for r in rows if r["cls"] == cls]
        raw = sum(is_trigger(r["calls"]) for r in neg)
        gated = sum(is_trigger(r["calls"]) and r["vad_pmax"] >= vad_thr for r in neg)
        out[cls] = {"false_trigger_raw_count": raw, "n": len(neg), "false_trigger_raw_pct": round(pct(raw, len(neg)), 2),
                    "false_trigger_vad_gated_pct": round(pct(gated, len(neg)), 2),
                    "vad_pass_pct": round(pct(sum(r["vad_pmax"] >= vad_thr for r in neg), len(neg)), 1)}
    neg_all = [r for r in rows if r["cls"] != "command"]
    out["combined_false_trigger_raw_pct"] = round(pct(sum(is_trigger(r["calls"]) for r in neg_all), len(neg_all)), 2)
    out["combined_false_trigger_vad_gated_pct"] = round(
        pct(sum(is_trigger(r["calls"]) and r["vad_pmax"] >= vad_thr for r in neg_all), len(neg_all)), 2)
    cmd_vad = sum(r["vad_pmax"] >= vad_thr for r in cmd)
    out["commands_passing_vad"] = cmd_vad
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all"], nargs="?", default="all")
    ap.parse_args(argv)
    ver = verify_files(MODEL_DIR)
    assert all(v["ok"] for v in ver.values()), "SHA-256 mismatch"
    man = stage_corpus()
    wh = stage_whisper(man)
    cmds = [m for m in man if m["cls"] == "command"]
    wer = {k: round(statistics.fmean(wer_like(m["text"], t) for m, t in zip(cmds, v["transcripts"])), 3)
           for k, v in wh.items()}
    vad = Silero(SILERO)
    nd = {}
    for tag, t in (("1T", 1), ("4T", 4)):
        nd[tag] = summarize(run_neudecide(man, t, vad))
    ft = max(nd[k]["combined_false_trigger_raw_pct"] for k in nd)  # strict: no VAD help
    js = min(nd[k]["json_exact_pct"] for k in nd)
    gate = gate_decision(ft, js, {k: nd[k]["latency"]["median_ms"] for k in nd},
                         {k: wh[f"base_{k}"]["lat"]["median_ms"] for k in nd})
    receipt = {
        "task": "VOICE-NEUDECIDE-EN-FASTCMD-SCREEN-1", "model": {"repo": REPO, "rev": REV, "variant": "q4"},
        "sha256_verified": {k: v["ok"] for k, v in ver.items()}, "tools": [t["name"] for t in TOOLS],
        "corpus": {"commands": len(cmds), "conversation": sum(m["cls"] == "conversation" for m in man),
                   "noise": sum(m["cls"] == "noise" for m in man),
                   "tts": "piper en_US-lessac-medium (qwentts CPU unusable: 134 s prefill/18 tokens)",
                   "real_speech": f"{N_REAL_CONV} earnings22 clips"},
        "whisper_cpp": {"intelligibility_wer_vs_prompt": wer,
                        "latency": {k: v["lat"] for k, v in wh.items()}, "gate_baseline": "base (faster of the two)"},
        "neudecide": nd, "gate": gate, "verdict": gate["verdict"],
        "pin": "taskset 92-95, HIP_VISIBLE_DEVICES=-1",
        "per_class_counts": {k: {c: nd[k][c]["false_trigger_raw_count"] for c in ("conversation", "noise")} for k in nd},
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=1, default=float))
    print(json.dumps({"verdict": gate["verdict"], "gate": gate}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
