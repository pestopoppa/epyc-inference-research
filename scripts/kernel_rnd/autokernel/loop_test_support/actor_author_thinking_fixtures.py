"""Shared actor author thinking test fixtures."""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..loop import actors

MODEL = "qwen-gpu/qwen3.8-27b"


KWARG = {"enable_thinking": False}


SCHEMA = "https://opencode.ai/config.json"


REAL_GLOBAL = Path.home() / ".config" / "opencode" / "opencode.jsonc"


#: The wire tests run the REAL installed opencode (v2.2.5 `run` claims the host's managed
#: service port, which a live `opencode serve --service` already holds, and it spawns
#: processes). They are opt-in -- AK_OPENCODE_WIRE=1 on a host with no opencode service --
#: and the argv shape is covered offline by fake binaries (`test_actors.OpencodeFlagStyle`).
OPENCODE = shutil.which("opencode") if os.environ.get("AK_OPENCODE_WIRE") == "1" else None


#: Scratch space for the wire test (the host blocks /tmp for some sessions).
SCRATCH_BASE = Path("/mnt/raid0/llm/tmp")


def _model_entry(config: dict) -> dict:
    return config.get("provider", {}).get("qwen-gpu", {}).get("models", {}).get(
        "qwen3.8-27b", {})


class _Recorder(BaseHTTPRequestHandler):
    """Records every request; answers chat completions with a minimal SSE stream (or a
    JSON completion when stream is false). Serves nothing else."""
    bodies: list = []

    def log_message(self, *_a):   # quiet
        pass

    def _send(self, code: int, ctype: str, payload: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        type(self).bodies.append({"method": "GET", "path": self.path})
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, "application/json", json.dumps(
                {"object": "list", "data": [{"id": "qwen3.8-27b", "object": "model"}]}).encode())
        else:
            self._send(404, "application/json", b"{}")

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"_raw": raw.decode("utf-8", "replace")}
        type(self).bodies.append({"method": "POST", "path": self.path, "body": body})
        if not self.path.endswith("/chat/completions"):
            self._send(404, "application/json", b"{}")
            return
        base = {"id": "chatcmpl-mock", "created": int(time.time()), "model": "qwen3.8-27b"}
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        if not body.get("stream"):
            self._send(200, "application/json", json.dumps({
                **base, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok"}}]}).encode())
            return
        chunks = [
            {**base, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"},
                          "finish_reason": None}]},
            {**base, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage},
        ]
        payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self._send(200, "text/event-stream", payload.encode())


def _jsonc_text_rebased(text: str, url: str) -> str:
    """The global config with qwen-gpu's baseURL pointed at the mock; refuses unless the
    :8083 URL occurs exactly once and no 8083 remains."""
    real = "http://127.0.0.1:8083/v1"
    if text.count(real) != 1:
        raise AssertionError(f"expected exactly one {real} in the global config")
    out = text.replace(real, url)
    live = "\n".join(line for line in out.splitlines() if not line.strip().startswith("//"))
    if ":8083" in live:   # comments may mention the port; no config value may
        raise AssertionError(":8083 still present after rebasing the global config")
    return out


def run_opencode_against_mock(role: str, seat: actors.ActorSeat, *, timeout_s: int = 120
                              ) -> tuple[list, dict, str]:
    """Run the installed opencode once for `role`'s seat against a recording mock.

    Returns (recorded requests, the per-call config, opencode stderr tail). No model
    server is involved: HOME and every XDG dir are scratch, the scratch global config is
    the host's with qwen-gpu's baseURL rewritten to the mock, and OPENCODE_CONFIG is the
    per-call config the seat wrote -- exactly what an actor call would load."""
    base = SCRATCH_BASE if SCRATCH_BASE.is_dir() else None
    with tempfile.TemporaryDirectory(prefix="ak-authorthink-mock-", dir=base) as tmp:
        tmp = Path(tmp)
        _Recorder.bodies = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
        port = server.server_address[1]
        if port == 8083:
            raise AssertionError("mock bound :8083")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            home = tmp / "home"
            (home / ".config" / "opencode").mkdir(parents=True)
            (home / ".config" / "opencode" / "opencode.jsonc").write_text(
                _jsonc_text_rebased(REAL_GLOBAL.read_text(encoding="utf-8"),
                                    f"http://127.0.0.1:{port}/v1"), encoding="utf-8")
            lane = tmp / "work" / "lane"
            lane.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(lane)], check=True, timeout=30)
            backend = dataclasses.replace(actors.backend_for(MODEL, "high"), binary=OPENCODE)
            if seat.bounded:
                planner = actors.AgentPlanner(workspace=lane, backend=backend, seat=seat)
                backend, extra = planner._seated(role, {})
            else:
                extra = actors._seat_call(seat, backend, role, lane, {})
            config = json.loads(Path(extra["OPENCODE_CONFIG"]).read_text())
            if "8083" in json.dumps(config):
                raise AssertionError("per-call config names :8083")
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith("OPENCODE_") and not k.startswith("XDG_")}
            env.update({"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
                        "XDG_DATA_HOME": str(home / ".local" / "share"),
                        "XDG_STATE_HOME": str(home / ".local" / "state"),
                        "XDG_CACHE_HOME": str(home / ".cache"),
                        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                        **extra})
            proc = subprocess.Popen(backend.argv("", lane, read_only=(role != "author")),
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, env=env, cwd=str(lane),
                                    start_new_session=True, text=True)
            try:
                _out, err = proc.communicate("Reply with the single word ok.",
                                             timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    _out, err = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    _out, err = proc.communicate()
            finally:
                try:   # nothing of our own session may outlive the call (MCP child etc.)
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return list(_Recorder.bodies), config, (err or "")[-2000:]
        finally:
            server.shutdown()
            server.server_close()


def _chat_bodies(records: list) -> list[dict]:
    return [r["body"] for r in records
            if r.get("method") == "POST" and r["path"].endswith("/chat/completions")]
