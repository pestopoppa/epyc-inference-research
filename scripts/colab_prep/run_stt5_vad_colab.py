#!/usr/bin/env python3
"""Colab runner: CS-8.STT5 missing CUDA arms + CS-22.V1 ONNX VAD grid.

stdlib-only at import; torch/datasets/onnxruntime/transformers/nemo are lazy.
Languages follow the 23a8d2edf receipt schema (en/it/de/fr, 40 clips each,
SNR 10/5/0 dB x 20 clips/lang noisy subset). Jobs checkpoint to --out.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

SEED = 42
SR = 16000
LANGS = {"en": "en_us", "it": "it_it", "de": "de_de", "fr": "fr_fr"}
SNRS = (10, 5, 0)
NOISES = ("white", "pink", "babble")
STT_ARMS = {
    "nemotron": "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "voxtral": "mistralai/Voxtral-Mini-4B-Realtime-2602",
    "voxtral_fallback": "mistralai/Voxtral-Mini-3B-2507",
    "whisper_anchor": "openai/whisper-large-v3-turbo",
}

# ---------------------------------------------------------------- stt_norm
MARKERS = ("[blank_audio]", "[music]", "[sound]", "[noise]", "[laughter]",
           "(silence)", "[ silence ]", "[silence]", "*")
_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _surface(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).casefold()
    t = t.replace("’", "'").replace("ʼ", "'").replace("-", " ")
    return " ".join(re.sub(r"[^\w\s']", " ", t).split())


def _en_num(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _EN_TENS[t] + ("" if u == 0 else " " + _EN_ONES[u])
    return "one hundred"


def stt_norm(text: str, lang: str = "en") -> str:
    """NFKC+casefold, marker strip, punct->space (apostrophes kept), hyphen split,
    closed en numerals 0-100 (hypothesis+reference alike), whitespace collapse."""
    t = unicodedata.normalize("NFKC", text or "").casefold()
    for m in MARKERS:
        t = t.replace(m, " ")
    toks = _surface(t).split()
    if lang == "en":
        toks = [_en_num(int(w)) if w.isdigit() and int(w) <= 100 else w for w in toks]
    return " ".join(" ".join(toks).split())


def _lev(a, b):
    """Return (S, D, I) via Levenshtein with backtrace-free counts (DP on tuples)."""
    prev = [(j, 0, 0, j) for j in range(len(b) + 1)]  # (cost,S,D,I) -> store cost first
    prev = [(j, 0, 0, j) for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(b) + 1):
            c, s, d, ins = prev[j - 1]
            opts = [(c + (a[i - 1] != b[j - 1]), s + (a[i - 1] != b[j - 1]), d, ins)]
            c, s, d, ins = prev[j]
            opts.append((c + 1, s, d + 1, ins))
            c, s, d, ins = cur[j - 1]
            opts.append((c + 1, s, d, ins + 1))
            cur.append(min(opts))
        prev = cur
    c, s, d, i = prev[-1]
    return s, d, i


def wer_counts(ref: str, hyp: str, lang: str = "en", normalise: bool = True):
    r = (stt_norm(ref, lang) if normalise else ref.strip()).split()
    h = (stt_norm(hyp, lang) if normalise else hyp.strip()).split()
    s, d, i = _lev(r, h)
    return {"S": s, "D": d, "I": i, "N": len(r), "empty": int(not h)}


def pooled_wer(pairs, lang="en", normalise=True) -> dict:
    tot = {"S": 0, "D": 0, "I": 0, "N": 0, "empty": 0}
    for ref, hyp in pairs:
        for k, v in wer_counts(ref, hyp, lang, normalise).items():
            tot[k] += v
    err = tot["S"] + tot["D"] + tot["I"]
    tot["n"] = len(pairs)
    tot["wer_pct"] = round(100.0 * err / tot["N"], 3) if tot["N"] else None
    return tot


# ---------------------------------------------------------------- noise / SNR
def make_noise(kind: str, n: int, rng: random.Random, speech_pool=None):
    if kind == "white":
        return [rng.gauss(0, 1) for _ in range(n)]
    if kind == "pink":  # Voss-McCartney-ish: 1/f via sum of octave-held white rows
        rows, k = 8, [0.0] * 8
        out = []
        for i in range(n):
            for r in range(rows):
                if i % (1 << r) == 0:
                    k[r] = rng.gauss(0, 1)
            out.append(sum(k))
        return out
    if kind == "babble":  # sum of 4 shifted speech clips (fallback pink)
        if not speech_pool:
            return make_noise("pink", n, rng)
        out = [0.0] * n
        for clip in rng.sample(speech_pool, min(4, len(speech_pool))):
            off = rng.randrange(max(1, len(clip)))
            for i in range(n):
                out[i] += clip[(off + i) % len(clip)]
        return out
    raise ValueError(kind)


def _power(x):
    return sum(v * v for v in x) / max(1, len(x))


def mix_at_snr(speech, noise, snr_db: float):
    """Scale noise so 10*log10(P_speech/P_noise)=snr_db; return speech+scaled noise."""
    ps, pn = _power(speech), _power(noise)
    if pn <= 0 or ps <= 0:
        return list(speech)
    g = math.sqrt(ps / (pn * 10 ** (snr_db / 10.0)))
    return [s + g * n for s, n in zip(speech, noise)]


def measured_snr_db(speech, mixed):
    noise = [m - s for s, m in zip(speech, mixed)]
    return 10 * math.log10(_power(speech) / _power(noise))


# ---------------------------------------------------------------- VAD logic
def probs_to_segments(probs, frame_ms, threshold, min_speech_ms, min_silence_ms,
                      pad_ms, total_ms=None):
    """Hysteresis state machine on per-frame speech probs -> [(start_ms,end_ms)].

    Enter speech when p>=thr; leave when p<thr-0.15 (floored at .01) for
    >=min_silence_ms. Segments shorter than min_speech_ms are dropped; kept
    segments are padded by pad_ms (clamped, overlapping merged).
    Each segment also carries decision end: returned via probs_to_segments_ex.
    """
    return [(s, e) for s, e, _ in probs_to_segments_ex(
        probs, frame_ms, threshold, min_speech_ms, min_silence_ms, pad_ms, total_ms)]


def probs_to_segments_ex(probs, frame_ms, threshold, min_speech_ms, min_silence_ms,
                         pad_ms, total_ms=None):
    neg = max(threshold - 0.15, 0.01)
    total_ms = total_ms if total_ms is not None else len(probs) * frame_ms
    raw, start, last_speech, sil = [], None, None, 0.0
    for i, p in enumerate(probs):
        t = i * frame_ms
        if start is None:
            if p >= threshold:
                start, last_speech, sil = t, t + frame_ms, 0.0
        elif p >= neg and p >= threshold:
            last_speech, sil = t + frame_ms, 0.0
        elif p < neg:
            sil += frame_ms
            if sil >= min_silence_ms:
                raw.append((start, last_speech, last_speech + min_silence_ms))
                start = None
        # neg<=p<thr: hold state, silence counter unchanged
    if start is not None:
        raw.append((start, last_speech, total_ms))
    kept = [(s, e, d) for s, e, d in raw if e - s >= min_speech_ms]
    out = []
    for s, e, d in kept:
        s2, e2 = max(0.0, s - pad_ms), min(total_ms, e + pad_ms)
        if out and s2 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e2), d)
        else:
            out.append((s2, e2, d))
    return out


def segments_to_mask(segs, frame_ms, n_frames):
    m = [0] * n_frames
    for s, e in segs:
        for i in range(int(s // frame_ms), min(n_frames, math.ceil(e / frame_ms))):
            m[i] = 1
    return m


def frame_metrics(pred, truth):
    tp = sum(1 for p, t in zip(pred, truth) if p and t)
    fp = sum(1 for p, t in zip(pred, truth) if p and not t)
    fn = sum(1 for p, t in zip(pred, truth) if not p and t)
    tn = len(truth) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fa = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec,
            "recall": rec, "f1": f1, "false_alarm_rate": fa}


def endpoint_latencies(true_segs, pred_ex):
    """For each true speech end, ms until the detector *declares* end
    (unpadded last-speech end + min_silence); uses first decision >= true end - tol."""
    lats = []
    for _, te in true_segs:
        cands = [d - te for s, e, d in pred_ex if e >= te - 100 and s <= te]
        if cands:
            lats.append(max(0.0, min(cands, key=abs)))
    return lats


def grid_silero():
    return [{"threshold": a, "min_speech_ms": b, "min_silence_ms": c, "pad_ms": d}
            for a, b, c, d in itertools.product((0.35, 0.5, 0.6), (100, 250),
                                                (100, 300, 700, 1200), (30, 100))]


def eval_grid(grid, clips, frame_ms):
    """clips: [{probs, truth_segs, dur_ms, cond}] -> one row per config."""
    rows = []
    for cfg in grid:
        agg = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        lats = []
        for c in clips:
            ex = probs_to_segments_ex(c["probs"], frame_ms, cfg["threshold"],
                                      cfg["min_speech_ms"], cfg["min_silence_ms"],
                                      cfg["pad_ms"], c["dur_ms"])
            n = len(c["probs"])
            m = frame_metrics(segments_to_mask([(s, e) for s, e, _ in ex], frame_ms, n),
                              segments_to_mask(c["truth_segs"], frame_ms, n))
            for k in agg:
                agg[k] += m[k]
            lats += endpoint_latencies(c["truth_segs"], ex)
        tot = frame_metrics([1] * agg["tp"] + [1] * agg["fp"] + [0] * agg["fn"] + [0] * agg["tn"],
                            [1] * agg["tp"] + [0] * agg["fp"] + [1] * agg["fn"] + [0] * agg["tn"])
        rows.append({**cfg, "f1": round(tot["f1"], 4), "recall": round(tot["recall"], 4),
                     "false_alarm_rate": round(tot["false_alarm_rate"], 4),
                     "latency_ms_mean": round(sum(lats) / len(lats), 1) if lats else None,
                     "n_endpoints": len(lats)})
    return rows


# ---------------------------------------------------------------- checkpoint
def load_ckpt(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def save_ckpt(p: Path, d: dict):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True))
    tmp.replace(p)


# ---------------------------------------------------------------- data (lazy)
def load_fleurs(n_per_lang=40):
    from datasets import load_dataset  # lazy
    out = {}
    for lg, cfg in LANGS.items():
        ds = load_dataset("google/fleurs", cfg, split="test", streaming=True, trust_remote_code=True)
        clips = []
        for ex in ds:
            clips.append({"id": f"{lg}_{ex['id']}", "audio": list(map(float, ex["audio"]["array"])),
                          "ref": ex["transcription"], "lang": lg})
            if len(clips) >= n_per_lang:
                break
        out[lg] = clips
    return out


def load_earnings22(n=60):
    from datasets import load_dataset
    last = None
    candidates = [
        ("distil-whisper/earnings22", "chunked", "test"),
        ("hf-audio/esb-datasets-test-only-sorted", "earnings22", "test"),
        ("anton-l/earnings22_baseline_5_gram", None, "test"),
    ]
    for name, cfg, split in candidates:
        try:
            kw = {"split": split, "streaming": True}
            ds = load_dataset(name, cfg, **kw) if cfg else load_dataset(name, **kw, trust_remote_code=True)
            out = []
            for ex in ds:
                a = ex["audio"]["array"]
                txt = ex.get("sentence") or ex.get("transcription") or ex.get("text") or ""
                if len(a) / SR <= 30 and txt.strip():
                    out.append({"id": f"e22_{len(out)}", "audio": list(map(float, a)), "ref": txt, "lang": "en"})
                if len(out) >= n:
                    break
            if out:
                return out, f"{name}:{cfg or 'default'}"
        except Exception as e:  # noqa: BLE001 - recorded honestly
            last = repr(e)
    return [], f"UNAVAILABLE ({last})"


def make_noisy(clips_by_lang, per_lang=20):
    rng = random.Random(SEED)
    pool = [c["audio"] for cl in clips_by_lang.values() for c in cl][:12]
    noisy = []
    for cl in clips_by_lang.values():
        for snr in SNRS:
            for c in cl[:per_lang]:
                kind = NOISES[rng.randrange(3)]
                nz = make_noise(kind, len(c["audio"]), rng, pool)
                noisy.append({**c, "id": f"{c['id']}_snr{snr}", "snr": snr, "noise": kind,
                              "audio": mix_at_snr(c["audio"], nz, snr)})
    return noisy


# ---------------------------------------------------------------- ASR arms
def build_transcriber(arm: str):
    """Return (fn(audio_list)->str, meta). Raises on failure (caller records)."""
    import numpy as np  # lazy
    mid = STT_ARMS[arm]
    if arm == "whisper_anchor":
        import torch
        from transformers import pipeline
        p = pipeline("automatic-speech-recognition", model=mid, torch_dtype=torch.float16, device=0)
        return (lambda a, lang="en": p({"raw": np.asarray(a, "float32"), "sampling_rate": SR},
                generate_kwargs={"language": lang, "task": "transcribe"})["text"], {"model": mid})
    if arm == "nemotron":
        import nemo.collections.asr as nemo_asr
        m = nemo_asr.models.ASRModel.from_pretrained(mid).cuda().eval()
        def f(a, lang="en"):
            import tempfile

            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav") as t:
                sf.write(t.name, np.asarray(a, "float32"), SR)
                r = m.transcribe([t.name])
                r = r[0] if isinstance(r, tuple) else r
                return getattr(r[0], "text", r[0])
        return f, {"model": mid}
    if arm == "voxtral":
        import torch
        from huggingface_hub import model_info
        from transformers import AutoProcessor, VoxtralForConditionalGeneration
        used = mid
        try:
            rev = model_info(used).sha
            proc = AutoProcessor.from_pretrained(used)
            mod = VoxtralForConditionalGeneration.from_pretrained(used, torch_dtype=torch.bfloat16, device_map="cuda")
        except Exception as e:  # noqa: BLE001  # realtime needs custom streaming API -> documented fallback
            used = STT_ARMS["voxtral_fallback"]
            rev = model_info(used).sha
            proc = AutoProcessor.from_pretrained(used)
            mod = VoxtralForConditionalGeneration.from_pretrained(used, torch_dtype=torch.bfloat16, device_map="cuda")
            meta_note = f"realtime load failed: {e!r}"
        else:
            meta_note = None
        def f(a, lang="en"):
            inp = proc.apply_transcription_request(language=lang, audio=np.asarray(a, "float32"),
                                                   model_id=used, return_tensors="pt").to("cuda", torch.bfloat16)
            out = mod.generate(**inp, max_new_tokens=256, do_sample=False)
            return proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return f, {"model": used, "revision": rev, "fallback_note": meta_note}
    raise KeyError(arm)


def job_stt5(out: Path, arms, n_per_lang=40, n_e22=60):
    ck_path = out / "cs8_stt5_cuda_arms_receipt.json"
    ck = load_ckpt(ck_path)
    ck.setdefault("row", "CS-8.STT5"); ck.setdefault("seed", SEED); ck.setdefault("arms", {})
    t0 = time.time()
    clean = load_fleurs(n_per_lang)
    noisy = make_noisy(clean)
    e22, e22_name = load_earnings22(n_e22)
    ck["earnings22_dataset"] = e22_name
    for arm in arms:
        if arm in ck["arms"] and ck["arms"][arm].get("status") == "ok":
            continue
        try:
            fn, meta = build_transcriber(arm)
        except Exception as e:  # noqa: BLE001 fail-closed, honest
            ck["arms"][arm] = {"status": "load_failed", "error": repr(e)[:500]}
            save_ckpt(ck_path, ck); continue
        res = {"status": "ok", **meta, "clean": {}, "noisy": {}, "earnings22": {}, "errors": 0}
        def run(clips, lang, fn=fn, res=res):
            pairs, rtfs = [], []
            for c in clips:
                t = time.time()
                try:
                    h = fn(c["audio"], lang)
                except Exception:  # noqa: BLE001
                    h = ""; res["errors"] += 1
                rtfs.append((time.time() - t) / (len(c["audio"]) / SR))
                pairs.append((c["ref"], h))
            r = pooled_wer(pairs, lang); r["raw_wer_pct"] = pooled_wer(pairs, lang, False)["wer_pct"]
            r["mean_rtf"] = round(sum(rtfs) / max(1, len(rtfs)), 4)
            return r
        for lg, cl in clean.items():
            res["clean"][lg] = run(cl, lg)
        for lg in clean:
            for snr in SNRS:
                sub = [c for c in noisy if c["lang"] == lg and c["snr"] == snr]
                res["noisy"][f"{lg}_snr{snr}db"] = run(sub, lg)
        res["earnings22"] = run(e22, "en")
        ck["arms"][arm] = res
        save_ckpt(ck_path, ck)
    ck["total_wall_s"] = round(time.time() - t0, 1)
    save_ckpt(ck_path, ck)
    return ck


# ---------------------------------------------------------------- VAD job
def build_vad_bench(clips, n=100, seed=SEED):
    """Pad each speech clip with silence/noise; truth = exact speech span (ms)."""
    rng = random.Random(seed)
    bench = []
    pool = [c["audio"] for c in clips][:12]
    for i, c in enumerate(clips[:n]):
        a = c["audio"]
        pre, post = rng.randint(500, 1500), rng.randint(500, 1500)
        lead = [0.0] * (SR * pre // 1000); tail = [0.0] * (SR * post // 1000)
        base = lead + a + tail
        truth = [(pre, pre + len(a) * 1000 / SR)]
        for cond, snr in (("clean", None), ("snr5", 5), ("snr0", 0)):
            audio = base if snr is None else mix_at_snr(base, make_noise(NOISES[i % 3], len(base), rng, pool), snr)
            bench.append({"id": f"{c['id']}_{cond}", "cond": cond, "audio": audio,
                          "truth_segs": truth, "dur_ms": len(base) * 1000 / SR})
    return bench


def _frames(audio, size):
    n = len(audio) // size
    return [audio[i * size:(i + 1) * size] for i in range(n)]


def silero_probs(sess, audio):
    import numpy as np
    state = np.zeros((2, 1, 128), "float32"); sr = np.array(SR, "int64"); probs = []
    ctx = np.zeros((1, 64), "float32")
    for fr in _frames(audio, 512):
        x = np.concatenate([ctx, np.asarray(fr, "float32")[None]], 1)
        out, state = sess.run(None, {"input": x, "state": state, "sr": sr})
        ctx = x[:, -64:]; probs.append(float(out[0][0]))
    return probs


def job_vad(out: Path, n_clips=100):
    import onnxruntime as ort  # lazy
    from huggingface_hub import hf_hub_download
    ck_path = out / "cs22_v1_vad_grid_receipt.json"
    ck = load_ckpt(ck_path); ck.setdefault("row", "CS-22.V1"); ck.setdefault("seed", SEED)
    ck.setdefault("detectors", {})
    clips = load_fleurs(max(1, n_clips // 4))
    bench = build_vad_bench([c for cl in clips.values() for c in cl], n_clips)
    ck["n_clips"] = len(bench)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    # --- Silero (frame 32 ms)
    if ck["detectors"].get("silero", {}).get("status") != "ok":
        try:
            p = hf_hub_download("onnx-community/silero-vad", "onnx/model.onnx")
            sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
            t = time.time(); dur = 0.0
            for b in bench:
                b["probs"] = silero_probs(sess, b["audio"]); dur += b["dur_ms"] / 1000
            rtf = (time.time() - t) / dur
            ck["detectors"]["silero"] = {"status": "ok", "rtf": round(rtf, 5), "frame_ms": 32,
                                         "grid": eval_grid(grid_silero(), bench, 32)}
        except Exception as e:  # noqa: BLE001
            ck["detectors"]["silero"] = {"status": "failed", "error": repr(e)[:500]}
        save_ckpt(ck_path, ck)
    # --- TEN VAD / FireRedVAD: native wrappers; fail-closed if package/model missing.
    for name, pkg in (("ten_vad", "ten_vad"), ("fireredvad", "fireredvad")):
        if ck["detectors"].get(name, {}).get("status") == "ok":
            continue
        try:
            mod = __import__(pkg)
            hops = (160, 256) if name == "ten_vad" else (160,)
            res = []
            for hop in hops:
                fms = hop * 1000 / SR
                t = time.time(); dur = 0.0; cl = []
                for b in bench:
                    pr = _ext_probs(name, mod, b["audio"], hop)
                    cl.append({**b, "probs": pr}); dur += b["dur_ms"] / 1000
                rtf = (time.time() - t) / dur
                grid = [{"threshold": th, "min_speech_ms": 100, "min_silence_ms": 300, "pad_ms": 30}
                        for th in ((0.3, 0.5, 0.7))]
                for r in eval_grid(grid, cl, fms):
                    res.append({**r, "hop": hop, "rtf": round(rtf, 5)})
            ck["detectors"][name] = {"status": "ok", "grid": res}
        except Exception as e:  # noqa: BLE001
            ck["detectors"][name] = {"status": "failed", "error": repr(e)[:500]}
        save_ckpt(ck_path, ck)
    return ck


def _ext_probs(name, mod, audio, hop):
    import numpy as np
    pcm = (np.clip(np.asarray(audio, "float32"), -1, 1) * 32767).astype("int16")
    if name == "ten_vad":
        v = mod.TenVad(hop, 0.5)
        return [v.process(pcm[i:i + hop])[0] for i in range(0, len(pcm) - hop + 1, hop)]
    det = mod.FireRedStreamVad()  # raises if API differs -> recorded as failed
    return [float(det.process(pcm[i:i + hop])) for i in range(0, len(pcm) - hop + 1, hop)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("stt5", "vad", "all"), default="all")
    ap.add_argument("--out", default="receipts")
    ap.add_argument("--arms", default="whisper_anchor,nemotron,voxtral")
    ap.add_argument("--n-per-lang", type=int, default=40)
    ap.add_argument("--n-earnings", type=int, default=60)
    ap.add_argument("--n-vad-clips", type=int, default=100)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.job in ("stt5", "all"):
        job_stt5(out, a.arms.split(","), a.n_per_lang, a.n_earnings)
    if a.job in ("vad", "all"):
        job_vad(out, a.n_vad_clips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
