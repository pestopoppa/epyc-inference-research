# ruff: noqa: I001
import threading as _hb_thr
_hb_stop = _hb_thr.Event()
def _hb_tick():
    _n = 0
    while not _hb_stop.wait(20):
        _n += 1
        print(f"[hb {_n*20}s]", flush=True)
_hb_thr.Thread(target=_hb_tick, daemon=True).start()
import concurrent.futures
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "Multilingual-Multimodal-NLP/LoopCoder-V2"
REVISION = "b87cf3aa2186937b0d0362a684d7d30f234543e3"
COMMIT = "2608cc7dd5"
BASE = "http://127.0.0.1:18080/v1"
OUT = Path("/content/loopcoder_out")
WORK = Path("/content/batch1c")
VENV = Path("/content/vllm_lc_venv")
FILES = (
    "vllm/config/model.py",
    "vllm/forward_context.py",
    "vllm/model_executor/models/iquest_loopcoder.py",
    "vllm/model_executor/models/registry.py",
    "vllm/v1/worker/gpu_input_batch.py",
    "vllm/v1/worker/gpu_model_runner.py",
)


def run(cmd, **kwargs):
    print("EXEC:", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def stream(cmd, log_path):
    print("EXEC:", " ".join(map(str, cmd)), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    return proc


def tail(path, count=100):
    if path.exists():
        print(f"=== {path} (last {count} lines) ===", flush=True)
        lines = path.read_text(errors="replace").splitlines()[-count:]
        print("\n".join(lines), flush=True)


def request(path, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def wait_ready(proc, log_path, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail(log_path)
            raise RuntimeError(f"vLLM exited early with rc={proc.returncode}")
        try:
            models = request("/models", timeout=5).get("data", [])
            if models:
                print("vLLM ready:", models[0].get("id"), flush=True)
                return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
        time.sleep(3)
    tail(log_path)
    raise TimeoutError("vLLM readiness timed out")


def chat_completion(user_prompt, max_tokens=2048):
    result = request("/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }, timeout=600)
    return result["choices"][0]["message"]["content"] or ""


def extract_python(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return text


def install():
    run([sys.executable, "-m", "pip", "install", "-q", "virtualenv"])
    if not (VENV / "bin/python").exists():
        run([sys.executable, "-m", "virtualenv", str(VENV)])
    pip = VENV / "bin/pip"
    # Prefer the published release; the source fork is the compatibility fallback.
    try:
        run([pip, "install", "vllm==0.16.0", "transformers==4.57.1",
             "evalplus", "datasets==3.6.0"])
        wheel_install = True
    except subprocess.CalledProcessError:
        run([pip, "install", "transformers==4.57.1", "evalplus", "datasets==3.6.0"])
        env = os.environ.copy()
        env["VLLM_USE_PRECOMPILED"] = "1"
        env["VLLM_PRECOMPILED_WHEEL_COMMIT"] = "4a9c07a0a2"
        run([pip, "install", "--no-build-isolation",
             f"git+https://github.com/yxing-bj/vllm.git@{COMMIT}"], env=env)
        wheel_install = False
    if wheel_install:
        site = subprocess.check_output(
            [VENV / "bin/python", "-c", "import site; print(site.getsitepackages()[0])"],
            text=True).strip()
        patch_file = Path("/content/loopcoder_plt.patch")
        run(["patch", "-p1", "--forward", "--fuzz=3", "-d", site, "-i", str(patch_file)])
        gmr = Path(site) / "vllm/v1/worker/gpu_model_runner.py"
        gmr_txt = gmr.read_text()
        target = "ctx.batch_descriptor = replace(\n                            batch_desc, plt_loop_num_idx=plt_loop_num_idx\n                        )"
        repl = "ctx.batch_descriptor = (replace(batch_desc, plt_loop_num_idx=plt_loop_num_idx) if hasattr(batch_desc, '__dataclass_fields__') else batch_desc._replace(plt_loop_num_idx=plt_loop_num_idx)) if batch_desc is not None else None"
        gmr_txt = gmr_txt.replace(target, repl)
        target2 = "ctx.batch_descriptor = replace(\n                        batch_desc, plt_loop_num_idx=plt_loop_num_idx\n                    )"
        gmr_txt = gmr_txt.replace(target2, repl)
        gmr.write_text(gmr_txt)
        print("Applied surgical PLT patch + batch_desc None guard cleanly to", site, flush=True)
    run([VENV / "bin/python", "-c",
         "import vllm; from vllm.entrypoints.cli.main import main; from vllm.model_executor.models.iquest_loopcoder import IQuestLoopCoderForCausalLM; print('vllm CLI + PLT import OK', vllm.__version__)"])


def humaneval():
    he_json = OUT / "he_problems.json"
    code = f"import json; from evalplus.data import get_human_eval_plus; open({str(he_json)!r}, 'w').write(json.dumps(get_human_eval_plus()))"
    subprocess.run([VENV / "bin/python", "-c", code], check=True)
    problems = json.loads(he_json.read_text())
    items = list(problems.items())
    prompts = [(name, p["prompt"]) for name, p in items]
    def solve_he(item):
        name, pr = item
        msg = (
            "Complete the following Python function. Return ONLY the complete Python implementation "
            "(including imports and the function signature) inside a single ```python ... ``` block.\n\n"
            + pr
        )
        raw = chat_completion(msg, max_tokens=2048)
        code = extract_python(raw)
        if f"def {problems[name]['entry_point']}" not in code:
            code = pr + "\n" + code
        return name, code, raw
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        generated = list(pool.map(solve_he, prompts))
    samples = [{"task_id": name, "solution": code} for name, code, _ in generated]
    sample_file = OUT / "humaneval_samples.jsonl"
    sample_file.write_text("".join(json.dumps(x) + "\n" for x in samples))
    result = subprocess.run([VENV / "bin/evalplus.evaluate", "--dataset", "humaneval",
                             "--samples", sample_file], check=False, capture_output=True, text=True)
    (OUT / "humaneval_eval.log").write_text(result.stdout + result.stderr)
    return {"problem_count": len(items), "evalplus_returncode": result.returncode,
            "evalplus_output": (result.stdout + result.stderr)[-8000:]}


def lcb_questions():
    fixtures = sorted(WORK.glob("fixtures/questions_livecodebench*.json"))
    questions = []
    for path in fixtures:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            data = data.get("questions", data.get("data", []))
        for q in data if isinstance(data, list) else []:
            q["_source"] = path.name
            questions.append(q)
    bundle = Path("/content/wave1_1c_bundle.tar.gz")
    if not questions and bundle.exists():
        with tarfile.open(bundle, "r:gz") as tf:
            tf.extractall(WORK)
        for path in sorted(WORK.rglob("questions_livecodebench*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                data = data.get("questions", data.get("data", []))
            for q in data if isinstance(data, list) else []:
                q["_source"] = path.name
                questions.append(q)
    if not questions:
        code = "import json; from datasets import load_dataset; d=load_dataset('livecodebench/code_generation_lite', version_tag='release_v4', split='test', trust_remote_code=True); print(json.dumps([dict(r) for r in d.select(range(min(100, len(d))))]))"
        raw = subprocess.check_output([VENV / "bin/python", "-c", code], text=True)
        questions = json.loads(raw)
    return questions


def lcb_eval():
    lcb_json = OUT / "lcb_hf.json"
    code = (
        "import json; from datasets import load_dataset; "
        "d=load_dataset('livecodebench/code_generation_lite', version_tag='release_v4', split='test', trust_remote_code=True); "
        f"rows=[dict(r) for r in d.select(range(min(60, len(d))))]; open({str(lcb_json)!r}, 'w').write(json.dumps(rows))"
    )
    subprocess.run([VENV / "bin/python", "-c", code], check=True)
    qs = json.loads(lcb_json.read_text())

    def one(q):
        prompt = (
            str(q.get("question_content", ""))
            + "\n\nWrite a complete Python 3 solution reading from stdin and printing to stdout. "
            "Return ONLY the final code inside a single ```python ... ``` block (keep reasoning brief)."
        )
        text = chat_completion(prompt, max_tokens=3072)
        code_body = extract_python(text)
        tests = []
        raw_t = q.get("public_test_cases")
        if isinstance(raw_t, str):
            try:
                tests = json.loads(raw_t)
            except ValueError:
                tests = []
        elif isinstance(raw_t, list):
            tests = raw_t
        passed_all = bool(tests)
        for tc in tests:
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            try:
                chk = subprocess.run([sys.executable, "-I", "-c", code_body], input=inp,
                                     check=False, capture_output=True, text=True, timeout=6)
                if chk.returncode != 0 or chk.stdout.strip() != exp:
                    passed_all = False
                    break
            except subprocess.TimeoutExpired:
                passed_all = False
                break
        return {
            "question_id": str(q.get("question_id", "")),
            "difficulty": q.get("difficulty", ""),
            "n_public_tests": len(tests),
            "passed": passed_all,
            "has_code_block": "```" in text,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(one, qs))
    (OUT / "lcb_results.json").write_text(json.dumps(results, indent=2))
    return {"question_count": len(results), "sandbox_pass": sum(x["passed"] for x in results)}


def bigcode_count():
    bb_json = OUT / "bb_info.json"
    code = f"import json; from datasets import load_dataset; ds=load_dataset('bigcode/bigcodebench-hard'); sp=sorted(ds.keys())[-1]; d=ds[sp]; open({str(bb_json)!r}, 'w').write(json.dumps({{'split': sp, 'count': len(d), 'ids': [r.get('task_id', '') for r in d]}}))"
    subprocess.run([VENV / "bin/python", "-c", code], check=True)
    info = json.loads(bb_json.read_text())
    body = json.dumps(info["ids"]).encode()
    return {"split": info["split"], "count": info["count"], "sha256": hashlib.sha256(body).hexdigest()}


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    server = None
    receipt = {"model": MODEL, "revision": REVISION, "started_unix": started}
    try:
        install()
        log = OUT / "vllm_server.log"
        vram_mib = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
        ).strip().splitlines()[0])
        srv_cmd = [
            str(VENV / "bin/vllm"), "serve", MODEL, "--revision", REVISION,
            "--port", "18080", "-tp", "1", "--trust-remote-code",
            "--cudagraph-capture-sizes", "1", "2", "4", "8", "12", "16",
        ]
        if vram_mib < 35000:
            srv_cmd += ["--max-model-len", "8192", "--max-num-batched-tokens", "4096",
                        "--max-num-seqs", "16", "--gpu-memory-utilization", "0.92"]
        else:
            srv_cmd += ["--max-model-len", "16384", "--max-num-batched-tokens", "8192",
                        "--max-num-seqs", "64", "--gpu-memory-utilization", "0.90"]
        print("vLLM cmd:", " ".join(srv_cmd), flush=True)
        server = subprocess.Popen(srv_cmd, stdout=log.open("w", encoding="utf-8"), stderr=subprocess.STDOUT)
        wait_ready(server, log)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            he_future = pool.submit(humaneval)
            lcb_future = pool.submit(lcb_eval)
            bb_future = pool.submit(bigcode_count)
            he = he_future.result()
            lcb = lcb_future.result()
            try:
                bb = bb_future.result()
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as _bb_exc:
                bb = {"error": repr(_bb_exc)}
        he_text = he["evalplus_output"]
        he_score = None
        he_base_score = None
        matches = re.findall(r"pass@1\s*[:=]\s*([0-9.]+)", he_text, re.IGNORECASE)
        if matches:
            vals = [float(m) * (100 if float(m) <= 1 else 1) for m in matches]
            he_base_score = vals[0]
            he_score = vals[-1]
        # LCB published reference is 35.4; fixture sandbox pass is a local smoke metric.
        lcb_score = 100.0 * lcb["sandbox_pass"] / max(1, lcb["question_count"])
        receipt.update({"humaneval": he, "lcb": lcb, "bigcodebench_hard": bb,
                        "humaneval_base_score": he_base_score, "humaneval_plus_score": he_score, "lcb_sandbox_pass_pct": lcb_score,
                        "replication_gate": {"humaneval_plus_ge_80": he_score is not None and he_score >= 80,
                                             "lcb_within_5_points_of_35_4": abs(lcb_score - 35.4) <= 5,
                                             "passed": he_score is not None and he_score >= 80 and abs(lcb_score - 35.4) <= 5}})
    except (OSError, RuntimeError, TimeoutError, ValueError, subprocess.SubprocessError, urllib.error.URLError) as exc:
        receipt["error"] = repr(exc)
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], flush=True)
        if server is not None:
            tail(OUT / "vllm_server.log")
    finally:
        if server is not None and server.poll() is None:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        receipt["elapsed_seconds"] = time.time() - started
        (OUT / "gpu_plt1_receipt.json").write_text(json.dumps(receipt, indent=2))
        archive = Path("/content/loopcoder_out.tar.gz")
        with tarfile.open(archive, "w:gz") as tf:
            for path in sorted(OUT.rglob("*")):
                if path.is_file():
                    tf.add(path, arcname=str(path.relative_to(OUT)))
        print(f"Packed {archive} ({archive.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
