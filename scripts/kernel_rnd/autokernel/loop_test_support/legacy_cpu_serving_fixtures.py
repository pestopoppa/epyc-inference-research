"""Shared legacy cpu serving test fixtures."""
import hashlib
import json
import sys
from pathlib import Path

from ..loop import resolved_recipe as rr
from . import resolved_recipe_fixtures as _recipe

#: Prelude for every out-of-process fake (llama-server, perf) a fixture writes: exit as
#: soon as the process that started it is gone, and never live past a hard cap. A
#: killed pytest cannot run the `finally` that terminates its fakes, so without this a
#: fake `llama-server` outlived its run by 1.7 days (DS41-C84, pytest-6516/6517). The
#: parent is polled (getppid), not PR_SET_PDEATHSIG: the death signal follows the
#: spawning THREAD, and fixtures spawn from worker threads that may end first.
FIXTURE_PARENT_WATCH = """
import os as _ak_os, threading as _ak_threading, time as _ak_time
def _ak_parent_watch(_parent=_ak_os.getppid(),
                     _cap=float(_ak_os.environ.get("AK_FIXTURE_MAX_S", "900"))):
    _end = _ak_time.monotonic() + _cap
    while _parent != 1 and _ak_os.getppid() == _parent and _ak_time.monotonic() < _end:
        _ak_time.sleep(0.25)
    _ak_os._exit(0)
_ak_threading.Thread(target=_ak_parent_watch, daemon=True, name="ak-parent-watch").start()
"""


def _requests():
    return tuple((f"prompt-{slot}", json.dumps({
        "prompt": f"original workload {slot}", "n_predict": 8, "temperature": 0.0,
        "top_k": 1, "seed": 17, "cache_prompt": False, "ignore_eos": True,
        "return_tokens": True, "stream": False}, separators=(",", ":")).encode())
        for slot in range(2))


def _server(build, template, port, rate):
    binary = build / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    raw_log, pid_log = build / "requests.jsonl", build / "pids"
    binary.write_text(f'''#!{sys.executable}
{FIXTURE_PARENT_WATCH}
import http.server, json, os, sys
from pathlib import Path
Path({str(pid_log)!r}).open("a").write(str(os.getpid()) + "\\n")
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        with open({str(raw_log)!r}, "a") as stream: stream.write(json.dumps(raw.hex()) + "\\n")
        request = json.loads(raw)
        body = json.dumps({{"stop": True, "timings": {{"predicted_n": request["n_predict"],
            "predicted_per_second": {rate!r}}}}}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)
class Server(http.server.HTTPServer): allow_reuse_address = True
Server(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
''')
    binary.chmod(0o700)
    dso = binary.parent / "libggml.so"
    dso.write_bytes(b"fixture-not-a-loaded-DSO")
    artifacts = _recipe._artifacts(template, build=build)
    for key in ("model", "executable"):
        artifacts[key]["sha256"] = hashlib.sha256(Path(artifacts[key]["path"]).read_bytes()).hexdigest()
    artifacts["dsos"][0]["sha256"] = hashlib.sha256(dso.read_bytes()).hexdigest()
    resolved = rr.resolve_canonical_launch(template, build_dir=build,
        command_argv=template.server_argv(build, port), topology_prefix=(),
        launch_environment=template.server_env(build, base={}),
        artifact_identities=artifacts, backend="cpu", environment_policy=_recipe._policy(),
        port=port, runtime_binary_dir=None, runtime_ld_paths=(),
        provenance={"export_sha256": "1" * 64, "instance_mode": "full", "source:fixture": "synthetic"})
    return resolved, raw_log, pid_log
