from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/stopharm/capture_and_train_ds41f_stopharm.py"
_spec = importlib.util.spec_from_file_location("ds41f_stopharm", SCRIPT)
M = importlib.util.module_from_spec(_spec)
sys.modules["ds41f_stopharm"] = M
_spec.loader.exec_module(M)


def test_decode_roundtrip_and_dim():
    v = np.array([0.5, -1.25, 3.0], dtype="<f2")
    b = base64.b64encode(v.tobytes()).decode()
    assert np.array_equal(M.decode_hidden_f16_b64(b, 3), v.astype(np.float32))
    with pytest.raises(ValueError):
        M.decode_hidden_f16_b64(b, 4)


def test_label_truth_table():
    assert M.label_trajectory_checkpoints(True, [True, False]) == [0, 1]
    assert M.label_trajectory_checkpoints(False, [True, False]) == [0, 0]


def test_mlp_learns_and_matches_forward():
    rng = np.random.default_rng(1)
    y = (rng.random(600) < 0.5).astype(np.float32)
    X = rng.standard_normal((600, 16)).astype(np.float32)
    X[:, 0] += 4 * y
    w = M.train_stopharm_mlp_numpy(X, y, epochs=10)
    p = M.predict_stopharm_mlp(w, X)
    pos, neg = p[y == 1], p[y == 0]
    auroc = (pos[:, None] > neg[None, :]).mean()
    assert auroc > 0.95
    x = (X - w["feat_mean"]) / w["feat_std"]
    h = M._gelu(x @ w["net.0.weight"].T + w["net.0.bias"])
    h = M._gelu(h @ w["net.2.weight"].T + w["net.2.bias"])
    z = (h @ w["net.4.weight"].T + w["net.4.bias"]).reshape(-1)
    assert np.allclose(p, 1 / (1 + np.exp(-z)), atol=1e-6)


def test_clopper_pearson_and_certify():
    assert M.clopper_pearson_upper(0, 323) == pytest.approx(0.00923, abs=2e-5)
    assert M.clopper_pearson_upper(5, 5) == 1.0
    rng = np.random.default_rng(0)
    sc = [rng.random(3) for _ in range(500)]
    hm = [(s < 0.05).astype(int) for s in sc]
    r = M.certify_thresholds(sc, hm)
    taus = [r[a]["tau"] for a in ("0.01", "0.02", "0.05") if r[a]["certified"]]
    assert taus == sorted(taus)
    bad = M.certify_thresholds([np.array([0.1])] * 10, [np.array([1])] * 10)
    assert bad["0.01"] == {"certified": False, "tau": None, "calib_ucb": None, "delta": 0.05}


def test_safetensors_and_export(tmp_path):
    d = M.INPUT_DIM
    t = {
        "feat_mean": np.zeros(d, np.float32),
        "feat_std": np.ones(d, np.float32),
        "net.0.weight": np.ones((128, d), np.float32),
        "net.0.bias": np.zeros(128, np.float32),
        "net.2.weight": np.ones((32, 128), np.float32),
        "net.2.bias": np.zeros(32, np.float32),
        "net.4.weight": np.ones((1, 32), np.float32),
        "net.4.bias": np.zeros(1, np.float32),
    }
    thr = {a: {"certified": False, "tau": None, "calib_ucb": None, "delta": 0.05}
           for a in ("0.01", "0.02", "0.05")}
    m = M.export_stopharm_artifact(tmp_path, t, thr)
    back = M.read_safetensors(tmp_path / M.WEIGHTS_FILE)
    assert all(np.array_equal(back[k], t[k]) for k in t)
    man = json.loads((tmp_path / M.MANIFEST_FILE).read_text())
    assert man == m
    assert man["schema"] == "epyc.colab_stopharm_predictor_qwen.v1"
    assert man["close_suffix"] == "\n</think>\n"
    assert (man["feat_dim"], man["input_dim"], man["layer_index"]) == (20480, 20486, 26)
    assert man["tensor_schema"]["net.0.weight"]["shape"] == [128, 20486]
    sha = hashlib.sha256((tmp_path / M.WEIGHTS_FILE).read_bytes()).hexdigest()
    assert man["weights_sha256"] == sha
    assert sha in (tmp_path / "SHA256SUMS").read_text()


def test_cli_synthetic_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--synthetic-smoke", "--out-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / M.WEIGHTS_FILE).exists()


def test_capture_and_train_http_end_to_end(tmp_path, capsys):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    dim = 8
    rng = np.random.default_rng(0)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if req.get("stopharm_dump_hidden"):
                assert req["stopharm_tap_layer"] == 26
                ck = []
                for i in range(3):
                    hv = rng.standard_normal(dim).astype("<f2")
                    ck.append({
                        "ckpt_idx": i, "pos": 10 * (i + 1), "log1p_pos": 1.0 + i,
                        "dist_prev_ckpt": 10, "mean_top20_entropy_last8": 0.5,
                        "norm_delta_hidden": 1.0, "cos_hidden_delta": 0.9,
                        "tap_layer": 26, "hidden_dim": dim, "hidden_dtype": "f16",
                        "hidden_f16_b64": base64.b64encode(hv.tobytes()).decode(),
                    })
                body = {"content": "a\n\nb\n\nc\n\nd</think>\nSo \\boxed{42}", "stopharm_checkpoints": ck}
            else:
                body = {"content": "\\boxed{42}" if len(req["prompt"]) % 2 else "\\boxed{7}"}
            out = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        pj = tmp_path / "p.jsonl"
        pj.write_text("".join(json.dumps({"id": i, "prompt": "q" * (i + 1), "answer": "42"}) + "\n" for i in range(30)))
        out = tmp_path / "art"
        rc = M.main([
            "--capture-and-train", "--capture-url", f"http://127.0.0.1:{srv.server_address[1]}",
            "--prompts-jsonl", str(pj), "--out-dir", str(out),
            "--resume-cache", str(tmp_path / "c.jsonl"),
        ])
    finally:
        srv.shutdown()
    assert rc == 0
    w = M.read_safetensors(out / "stopharm_predictor.safetensors")
    assert w["feat_mean"].shape == (dim + M.N_SCALARS,)
    man = json.loads((out / "stopharm_threshold_manifest.json").read_text())
    assert man["layer_index"] == 26 and set(man["thresholds"]) >= {"0.01", "0.02", "0.05"}
    for ln in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = ln.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 30
