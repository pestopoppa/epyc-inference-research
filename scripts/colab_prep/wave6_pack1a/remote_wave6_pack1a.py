# ruff: noqa
import threading as _hb_thr
_hb_stop = _hb_thr.Event()
def _hb_tick():
    _n = 0
    while not _hb_stop.wait(20):
        _n += 1
        print(f"[hb {_n*20}s]", flush=True)
_hb_thr.Thread(target=_hb_tick, daemon=True).start()
import json, os, subprocess, sys, tarfile, time, traceback, urllib.request
from pathlib import Path

t0 = time.time()
TAG = "pack1a"
OUT_TAR = Path("/content/wave6_pack1a_out.tar.gz")
work = Path(f"/content/{TAG}"); work.mkdir(parents=True, exist_ok=True)
out_dir = Path(f"/content/{TAG}_out"); out_dir.mkdir(parents=True, exist_ok=True)
bundle = Path(f"/content/{TAG}_bundle.tar.gz")
Q4REV = "3491e7cd686ae33d406931faf76db98fc6cb9c06"
Q4_URLS = [f"https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/{Q4REV}/Qwen4-35B-A3B-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
SMALL_URL = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
SMALL_FALLBACK = "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf"

def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)

def pack_now():
    tmp = OUT_TAR.with_name(OUT_TAR.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for pf in sorted(out_dir.rglob("*")):
            if pf.is_file() and pf.stat().st_size < 30 * 1024 * 1024:
                tf.add(pf, arcname=str(pf.relative_to(out_dir)))
    tmp.replace(OUT_TAR)
    print(f"Packed {OUT_TAR} ({OUT_TAR.stat().st_size} bytes)", flush=True)

def build_server():
    d = Path("/content/upstream_llama"); b = d / "build/bin/llama-server"
    if b.exists():
        return b
    if not d.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(d)])
    sh(["cmake", "-S", str(d), "-B", str(d / "build"), "-GNinja", "-DGGML_CUDA=ON", "-DLLAMA_CURL=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=native", "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"])
    sh(["cmake", "--build", str(d / "build"), "--target", "llama-server", "-j", str(min(12, os.cpu_count() or 4))])
    print(f"Built llama-server in {time.time()-t0:.1f}s", flush=True)
    return b

def fetch(url, dest_dir):
    dest_dir = Path(dest_dir); dest_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[1]
    if (dest_dir / name).exists() and not (dest_dir / (name + ".aria2")).exists():
        return dest_dir / name
    hdr = [f"--header=Authorization: Bearer {os.environ['HF_TOKEN']}"] if os.environ.get("HF_TOKEN") else []
    sh(["aria2c", "-x", "16", "-s", "16", "-k", "1M", "--file-allocation=none", "-c", "-d", str(dest_dir), "-o", name, *hdr, url])
    return dest_dir / name

_servers = []
def start_server(binp, model, alias, port, ctx_n, np_, log, extra=()):
    fp = open(out_dir / log, "w")
    cmd = [str(binp), "-m", str(model), "-ngl", "999", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", str(ctx_n), "-np", str(np_),
           "-b", "2048", "-ub", "512", "--host", "127.0.0.1", "--port", str(port), "--alias", alias, *extra]
    print("Starting:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=fp, stderr=subprocess.STDOUT)
    _servers.append((p, fp))
    for _ in range(450):
        if p.poll() is not None:
            raise RuntimeError("llama-server exited early: " + (out_dir / log).read_text()[-2000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("llama-server did not become healthy")

def stop_all():
    for p, fp in _servers:
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=15)
            except Exception: p.kill(); p.wait()
        fp.close()
    _servers.clear()

class LiveCtx:
    PORTS = {"big": 8000, "small": 8001}
    def __init__(self, embedder, embedder_name, small_name):
        self._embedder, self.embedder_name, self.small_name = embedder, embedder_name, small_name
        self._gsm = None
    def base_url(self, m): return f"http://127.0.0.1:{self.PORTS[m]}"
    def post(self, url, payload, timeout):
        payload = dict(payload); payload["model"] = "x"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    def chat(self, model, messages, max_tokens=64, grammar=None, json_schema=None, logprobs=False):
        pl = {"model": "x", "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "cache_prompt": False,
              "chat_template_kwargs": {"enable_thinking": False}}
        if grammar: pl["grammar"] = grammar
        if json_schema and json_schema != {"type": "object"}: pl["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "schema": json_schema, "strict": True}}
        elif json_schema: pl["response_format"] = {"type": "json_object"}
        if logprobs: pl["logprobs"] = True; pl["top_logprobs"] = 1
        r = self.post(self.base_url(model) + "/v1/chat/completions", pl, 600)
        ch = r["choices"][0]
        lps = [t["logprob"] for t in (ch.get("logprobs") or {}).get("content", [])] if logprobs else []
        return {"content": ch["message"].get("content") or "", "logprobs": lps, "usage": r.get("usage", {})}
    def embed(self, texts):
        return [list(map(float, v)) for v in self._embedder(texts)]
    def question_text(self, qid, ordinal):
        if self._gsm is None:
            from datasets import load_dataset
            self._gsm = list(load_dataset("openai/gsm8k", "main", split="test")) + list(load_dataset("openai/gsm8k", "main", split="train"))
        ex = self._gsm[int(ordinal)]
        gold = float(ex["answer"].split("####")[-1].strip().replace(",", ""))
        return ex["question"], gold, "ASSUMPTION: gsm8k test+train concat indexed by e7c_ordinal (manifest has no question text)"

def make_embedder():
    tok = os.environ.get("HF_TOKEN")
    if not tok and Path("/content/_hf_token.txt").is_file():
        tok = Path("/content/_hf_token.txt").read_text().strip()
        Path("/content/_hf_token.txt").unlink(missing_ok=True)
        if tok:
            os.environ["HF_TOKEN"] = tok
    if not tok:
        try:
            from google.colab import userdata
            tok = userdata.get("HF_TOKEN")
        except Exception:
            tok = None
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("google/embeddinggemma-300m", token=tok, truncate_dim=256)
        return (lambda ts: m.encode(list(ts), normalize_embeddings=True)[:, :256]), "google/embeddinggemma-300m@256d"
    except Exception as e:
        print("embeddinggemma unavailable, falling back:", repr(e)[:200], flush=True)
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return (lambda ts: m.encode(list(ts), normalize_embeddings=True)[:, :256]), "FALLBACK:sentence-transformers/all-MiniLM-L6-v2(384d->256 trunc)"
    except Exception as e:
        print("sentence-transformers fallback failed:", repr(e)[:200], flush=True)
    from fastembed import TextEmbedding
    m = TextEmbedding("BAAI/bge-small-en-v1.5")
    return (lambda ts: [v[:256] for v in m.embed(list(ts))]), "FALLBACK:fastembed/bge-small-en-v1.5(trunc256)"

rc = -1
try:
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    sh([sys.executable, "-m", "pip", "install", "-q", "ninja", "cmake", "datasets==3.6.0", "sentence-transformers", "fastembed"])
    subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], check=False)
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(work)
    sys.path.insert(0, str(work))
    import wave6_lib as W
    binp = build_server()
    big_shards = [fetch(u, "/content/models/qwen4") for u in Q4_URLS]
    small_name = None
    try:  # small-model infra failure only degrades CJ-16 / TOC-CMP-SMALL-JUDGE; the other 4 boxes still run
        try:
            small = fetch(SMALL_URL, "/content/models/small"); small_name = "Qwen3.5-2B-Q4_K_M"
        except Exception:
            small = fetch(SMALL_FALLBACK, "/content/models/small"); small_name = "Qwen3-1.7B-Q8_0"
        start_server(binp, small, small_name, 8001, 16384, 2, "small_server.log", extra=("--reasoning-budget", "0"))
    except Exception:
        traceback.print_exc(); small_name = None
    start_server(binp, big_shards[0], "Qwen4-35B-A3B", 8000, 32768, 2, "big_server.log", extra=("--reasoning-budget", "0"))
    try:
        emb, emb_name = make_embedder()
    except Exception as e:
        print("no embedder at all:", repr(e), flush=True)
        emb, emb_name = (lambda ts: (_ for _ in ()).throw(RuntimeError("no embedder"))), "UNAVAILABLE"
    ctx = LiveCtx(emb, emb_name, small_name)
    W.run_all(ctx, work, out_dir, **{"EV-CONF-2": {"reweight_prevalence": 0.9721}})
    rc = 0
except Exception:
    traceback.print_exc()
    rc = 1
finally:
    stop_all()
    try:
        (out_dir / "job_meta.json").write_text(json.dumps({"rc": rc, "elapsed_s": time.time() - t0}))
        pack_now()
    finally:
        _hb_stop.set()
    print(f"=== done rc={rc} total_elapsed={time.time()-t0:.1f}s ===", flush=True)
sys.exit(0 if rc == 0 else 1)
